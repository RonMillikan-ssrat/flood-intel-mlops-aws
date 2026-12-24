# Phase 7 on AWS (ADR 0012): what a cloud mapping job needs, and nothing that runs when no
# job does.
#
#   bucket        s3://floodintel-<account>: models/, maps/, runs/, monitoring/
#   images        ECR repository floodintel/floodintel
#   network       own VPC, no inbound traffic at all; instances reach the internet for data
#   logs          CloudWatch log group /floodintel/jobs, one stream per run
#   job template  spot instance that runs `floodintel cloud map`, then terminates itself
#   status page   s3://floodintel-status-<account>, public: what a web site shows (widget.js)
#
# IAM roles (the job's instance role, the release workflow's role) are not created here: the
# account owner creates them with grant_job_roles.sh and grant_release_push.sh, so the user
# Terraform runs as needs no IAM permissions. Job instances are not Terraform resources either:
# scripts/aws_job.sh launches one per job from the template. Between jobs the bill is the bucket
# and the images (cents a month).

data "aws_caller_identity" "me" {}

data "aws_availability_zones" "available" {
  state = "available"
}

locals {
  account = data.aws_caller_identity.me.account_id
  bucket  = "floodintel-${local.account}" # bucket names are global: the account makes it unique
  # Job role and instance profile: made by grant_job_roles.sh, referred to by name only
  job_profile = "floodintel-job"
  zones       = slice(data.aws_availability_zones.available.names, 0, 3)
}

# ------------------------------------------------------------------ storage

resource "aws_s3_bucket" "data" {
  bucket        = local.bucket
  force_destroy = false # `terraform destroy` refuses while maps are in it
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_ownership_controls" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    object_ownership = "BucketOwnerEnforced" # no ACLs: access is IAM and bucket policy only
  }
}

resource "aws_s3_bucket_versioning" "data" {
  bucket = aws_s3_bucket.data.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    id     = "undo-window"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      noncurrent_days = 7 # 7 days to undo a deletion or an overwrite
    }
    expiration {
      expired_object_delete_marker = true
    }
    abort_incomplete_multipart_upload {
      days_after_initiation = 1
    }
  }
}

resource "aws_ecr_repository" "floodintel" {
  name                 = "floodintel/floodintel"
  image_tag_mutability = "MUTABLE" # as on Artifact Registry: a re-run release may push again
  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "floodintel" {
  repository = aws_ecr_repository.floodintel.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "untagged images after 30 days; tagged (release) images are kept"
      selection = {
        tagStatus   = "untagged"
        countType   = "sinceImagePushed"
        countUnit   = "days"
        countNumber = 30
      }
      action = { type = "expire" }
    }]
  })
}

# ------------------------------------------------------------------ network

resource "aws_vpc" "jobs" {
  cidr_block           = "10.10.0.0/16"
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags                 = { Name = "floodintel" }
}

resource "aws_internet_gateway" "jobs" {
  vpc_id = aws_vpc.jobs.id
  tags   = { Name = "floodintel" }
}

# One public subnet per zone: if one zone has no spot capacity, aws_job.sh tries the next.
resource "aws_subnet" "jobs" {
  count                   = length(local.zones)
  vpc_id                  = aws_vpc.jobs.id
  availability_zone       = local.zones[count.index]
  cidr_block              = cidrsubnet(aws_vpc.jobs.cidr_block, 8, count.index)
  map_public_ip_on_launch = true # outbound only: the security group admits nothing
  tags                    = { Name = "floodintel-jobs-${local.zones[count.index]}" }
}

resource "aws_route_table" "jobs" {
  vpc_id = aws_vpc.jobs.id
  route {
    cidr_block = "0.0.0.0/0"
    gateway_id = aws_internet_gateway.jobs.id
  }
  tags = { Name = "floodintel" }
}

resource "aws_route_table_association" "jobs" {
  count          = length(aws_subnet.jobs)
  subnet_id      = aws_subnet.jobs[count.index].id
  route_table_id = aws_route_table.jobs.id
}

# S3 in the same region through the VPC, not the internet gateway (free; ICEYE, NOAA and our
# bucket are all in us-east-1)
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = aws_vpc.jobs.id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = [aws_route_table.jobs.id]
  tags              = { Name = "floodintel-s3" }
}

# No ingress rules: nothing can connect to a job instance. All outbound is allowed.
resource "aws_security_group" "jobs" {
  name        = "floodintel-jobs"
  description = "floodintel job instances: no inbound, all outbound"
  vpc_id      = aws_vpc.jobs.id
  egress {
    description = "data, images, logs"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

# ------------------------------------------------------------------ logs

resource "aws_cloudwatch_log_group" "jobs" {
  name              = "/floodintel/jobs"
  retention_in_days = var.log_retention_days
}

# ------------------------------------------------------------------ the job instance

resource "aws_launch_template" "job" {
  name        = "floodintel-job"
  description = "Spot instance: pulls the image, runs floodintel cloud map, terminates itself."
  # Amazon Linux 2023, resolved at each launch: always the current patched image
  image_id                             = "resolve:ssm:/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
  instance_type                        = var.job_instance_type
  instance_initiated_shutdown_behavior = "terminate" # `shutdown` at the end = gone, nothing left billed
  update_default_version               = true

  instance_market_options {
    market_type = "spot"
    spot_options {
      spot_instance_type             = "one-time"
      instance_interruption_behavior = "terminate"
    }
  }

  iam_instance_profile {
    name = local.job_profile
  }

  metadata_options {
    http_tokens                 = "required" # IMDSv2 only
    http_put_response_hop_limit = 1          # the job container uses the host network
    instance_metadata_tags      = "enabled"  # the script reads its run id from a tag
  }

  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size           = var.job_disk_gb
      volume_type           = "gp3"
      encrypted             = true
      delete_on_termination = true
    }
  }

  # Not a network_interfaces block: EC2 refuses one together with the --subnet-id with which
  # aws_job.sh picks the zone. The public IP comes from the subnet (map_public_ip_on_launch).
  vpc_security_group_ids = [aws_security_group.jobs.id]

  user_data = base64encode(templatefile("${path.module}/startup.sh.tftpl", {
    bucket    = aws_s3_bucket.data.bucket
    region    = var.region
    registry  = split("/", aws_ecr_repository.floodintel.repository_url)[0]
    log_group = aws_cloudwatch_log_group.jobs.name
    max_hours = var.job_max_run_hours
  }))

  tag_specifications {
    resource_type = "instance"
    tags          = { app = "floodintel", Name = "floodintel-job" }
  }
  tag_specifications {
    resource_type = "volume"
    tags          = { app = "floodintel" }
  }
}

# ------------------------------------------------------------------ the public status page

# A bucket of its own, readable by anyone: status.json, map thumbnails and the widget that a web
# site shows (floodintel status publish). The data bucket above stays private.
resource "aws_s3_bucket" "status" {
  bucket        = "floodintel-status-${local.account}"
  force_destroy = true # nothing here that the next run does not write again
}

resource "aws_s3_bucket_ownership_controls" "status" {
  bucket = aws_s3_bucket.status.id
  rule {
    object_ownership = "BucketOwnerEnforced"
  }
}

# Public through the bucket policy below only: no ACLs, and only reads.
resource "aws_s3_bucket_public_access_block" "status" {
  bucket                  = aws_s3_bucket.status.id
  block_public_acls       = true
  ignore_public_acls      = true
  block_public_policy     = false
  restrict_public_buckets = false
}

resource "aws_s3_bucket_policy" "status" {
  bucket = aws_s3_bucket.status.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid       = "PublicRead"
      Effect    = "Allow"
      Principal = "*"
      Action    = "s3:GetObject"
      Resource  = "${aws_s3_bucket.status.arn}/*"
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.status]
}

# The widget, on another site's page, fetches status.json from here: allow that, reads only
resource "aws_s3_bucket_cors_configuration" "status" {
  bucket = aws_s3_bucket.status.id
  cors_rule {
    allowed_methods = ["GET", "HEAD"]
    allowed_origins = ["*"]
    allowed_headers = ["*"]
    max_age_seconds = 3600
  }
}
