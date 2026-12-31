# The daily flood forecast (phase 10, ADR 0019). Nothing runs between the daily minutes.
#
#   floodcast-daily   Lambda, once a day: forecast -> s3://floodintel-<account>/forecasts/<day>.json
#                     and, public, s3://floodintel-status-<account>/prediction/latest.json
#   floodcast-api     Lambda with a public address: the latest forecast, whole or by gauge
#   schedule          19:15 UTC, after NOAA's 12 UTC run is complete (~18:35)
#   alarms            the daily run failed, or did not happen
#
# The buckets belong to infra/aws. The roles are made by the account owner with
# grant_forecast_roles.sh, and so is the parameter that holds the USGS key.

data "aws_caller_identity" "me" {}

locals {
  account       = data.aws_caller_identity.me.account_id
  bucket        = "floodintel-${local.account}"
  status_bucket = "floodintel-status-${local.account}"
  role          = "arn:aws:iam::${local.account}:role"
  image         = "${aws_ecr_repository.floodcast.repository_url}@${var.image_digest}"
  email         = var.alarm_email == "" ? [] : [var.alarm_email]
}

resource "aws_ecr_repository" "floodcast" {
  name = "floodintel/floodcast"
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "floodcast" {
  repository = aws_ecr_repository.floodcast.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "the newest 3 images: the one in use and two to go back to"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 3 }
      action       = { type = "expire" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "fn" {
  for_each          = toset(["floodcast-daily", "floodcast-api"])
  name              = "/aws/lambda/${each.key}"
  retention_in_days = 30
}

# ------------------------------------------------------------------ the daily run

resource "aws_lambda_function" "daily" {
  function_name = "floodcast-daily"
  description   = "Flood chances for the next 5 days at Houston-area gauges"
  role          = "${local.role}/floodcast-daily"
  package_type  = "Image"
  image_uri     = local.image
  memory_size   = 3008 # the most a new account may use; also sets its share of CPU
  timeout       = 900
  environment {
    variables = {
      BUCKET             = local.bucket
      STATUS_BUCKET      = local.status_bucket
      MODEL_SHA256       = var.model_sha256
      USGS_KEY_PARAMETER = "/floodintel/usgs-api-key"
    }
  }
  depends_on = [aws_cloudwatch_log_group.fn]
}

resource "aws_scheduler_schedule" "daily" {
  name                = "floodcast-daily"
  schedule_expression = "cron(15 19 * * ? *)"
  flexible_time_window {
    mode = "OFF"
  }
  target {
    arn      = aws_lambda_function.daily.arn
    role_arn = "${local.role}/floodcast-schedule"
  }
}

# A failed run is tried twice more, minutes later: a late file or a USGS hiccup
resource "aws_lambda_function_event_invoke_config" "daily" {
  function_name                = aws_lambda_function.daily.function_name
  maximum_retry_attempts       = 2
  maximum_event_age_in_seconds = 21600
}

# ------------------------------------------------------------------ the API

resource "aws_lambda_function" "api" {
  function_name = "floodcast-api"
  description   = "The latest flood forecast, public"
  role          = "${local.role}/floodcast-api"
  package_type  = "Image"
  image_uri     = local.image
  memory_size   = 512
  timeout       = 10
  image_config {
    command = ["floodcast.api.handler"]
  }
  environment {
    variables = { STATUS_BUCKET = local.status_bucket }
  }
  depends_on = [aws_cloudwatch_log_group.fn]
}

resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "NONE" # public on purpose: it only reads a file that is public already
  cors {
    allow_origins = ["*"]
    allow_methods = ["GET"]
    max_age       = 3600
  }
}

# A public address needs both permissions (AWS, since October 2025)
resource "aws_lambda_permission" "api_url" {
  statement_id           = "public-url"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "api_invoke" {
  statement_id             = "public-invoke-through-url"
  action                   = "lambda:InvokeFunction"
  function_name            = aws_lambda_function.api.function_name
  principal                = "*"
  invoked_via_function_url = true
}

# ------------------------------------------------------------------ alarms

resource "aws_sns_topic" "alarms" {
  name = "floodcast-alarms"
}

resource "aws_sns_topic_subscription" "email" {
  for_each  = toset(local.email)
  topic_arn = aws_sns_topic.alarms.arn
  protocol  = "email" # AWS sends a link that has to be confirmed once
  endpoint  = each.value
}

resource "aws_cloudwatch_metric_alarm" "failed" {
  alarm_name          = "floodcast-daily-failed"
  alarm_description   = "A daily flood forecast run failed. Log: /aws/lambda/floodcast-daily"
  namespace           = "AWS/Lambda"
  metric_name         = "Errors"
  dimensions          = { FunctionName = aws_lambda_function.daily.function_name }
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
}

resource "aws_cloudwatch_metric_alarm" "absent" {
  alarm_name          = "floodcast-daily-absent"
  alarm_description   = "No daily flood forecast run for a day. Schedule: floodcast-daily"
  namespace           = "AWS/Lambda"
  metric_name         = "Invocations"
  dimensions          = { FunctionName = aws_lambda_function.daily.function_name }
  statistic           = "Sum"
  period              = 86400
  evaluation_periods  = 1
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = [aws_sns_topic.alarms.arn]
}
