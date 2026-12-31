#!/usr/bin/env bash
# IAM for the daily flood forecast (ADR 0019). Run once by the account owner (an administrator),
# e.g. in AWS CloudShell, before the forecast is deployed:
#
#   bash grant_forecast_roles.sh [USER]       # USER: who deploys (default floodintel-claude)
#
# Creates three roles and lets USER hand each to the one service it is for:
#   floodcast-daily      Lambda: reads the model, writes forecasts, reads the USGS key
#   floodcast-api        Lambda: reads the published forecast, nothing else
#   floodcast-schedule   EventBridge Scheduler: starts the daily run, nothing else
# Re-running is harmless.
set -euo pipefail

USER_NAME=${1:-floodintel-claude}
REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="arn:aws:s3:::floodintel-${ACCOUNT}"
STATUS="arn:aws:s3:::floodintel-status-${ACCOUNT}"
LOGS="arn:aws:logs:${REGION}:${ACCOUNT}:log-group:/aws/lambda"
DAILY="arn:aws:lambda:${REGION}:${ACCOUNT}:function:floodcast-daily"
KEY="arn:aws:ssm:${REGION}:${ACCOUNT}:parameter/floodintel/usgs-api-key"

role() { # name, service, condition on who may assume it, policy
  local trust
  trust="{\"Version\": \"2012-10-17\", \"Statement\": [{\"Effect\": \"Allow\",
    \"Principal\": {\"Service\": \"$2\"}, \"Action\": \"sts:AssumeRole\"$3}]}"
  if aws iam get-role --role-name "$1" >/dev/null 2>&1; then
    aws iam update-assume-role-policy --role-name "$1" --policy-document "$trust"
  else
    aws iam create-role --role-name "$1" --assume-role-policy-document "$trust" \
      --description "floodintel daily forecast (infra/aws/grant_forecast_roles.sh)" >/dev/null
  fi
  aws iam put-role-policy --role-name "$1" --policy-name "$1" --policy-document "$4"
  echo "role $1: for $2"
}

role floodcast-daily lambda.amazonaws.com "" "$(cat <<JSON
{"Version": "2012-10-17", "Statement": [
  {"Sid": "Model", "Effect": "Allow", "Action": "s3:GetObject",
   "Resource": "${BUCKET}/models/floodcast/*"},
  {"Sid": "KeepForecasts", "Effect": "Allow", "Action": "s3:PutObject",
   "Resource": "${BUCKET}/forecasts/*"},
  {"Sid": "Publish", "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
   "Resource": "${STATUS}/prediction/*"},
  {"Sid": "FindPublished", "Effect": "Allow", "Action": "s3:ListBucket",
   "Resource": "${STATUS}", "Condition": {"StringLike": {"s3:prefix": "prediction/*"}}},
  {"Sid": "UsgsKey", "Effect": "Allow", "Action": "ssm:GetParameter", "Resource": "${KEY}"},
  {"Sid": "Logs", "Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
   "Resource": "${LOGS}/floodcast-daily:*"}
]}
JSON
)"

role floodcast-api lambda.amazonaws.com "" "$(cat <<JSON
{"Version": "2012-10-17", "Statement": [
  {"Sid": "Published", "Effect": "Allow", "Action": "s3:GetObject",
   "Resource": "${STATUS}/prediction/latest.json"},
  {"Sid": "Logs", "Effect": "Allow", "Action": ["logs:CreateLogStream", "logs:PutLogEvents"],
   "Resource": "${LOGS}/floodcast-api:*"}
]}
JSON
)"

role floodcast-schedule scheduler.amazonaws.com \
  ", \"Condition\": {\"StringEquals\": {\"aws:SourceAccount\": \"${ACCOUNT}\"}}" "$(cat <<JSON
{"Version": "2012-10-17", "Statement": [
  {"Sid": "StartDaily", "Effect": "Allow", "Action": "lambda:InvokeFunction",
   "Resource": "${DAILY}"}
]}
JSON
)"

ARN="arn:aws:iam::${ACCOUNT}:role"
aws iam put-user-policy --user-name "$USER_NAME" --policy-name floodcast-pass-roles \
  --policy-document "$(cat <<JSON
{"Version": "2012-10-17", "Statement": [
  {"Sid": "ToLambda", "Effect": "Allow", "Action": "iam:PassRole",
   "Resource": ["${ARN}/floodcast-daily", "${ARN}/floodcast-api"],
   "Condition": {"StringEquals": {"iam:PassedToService": "lambda.amazonaws.com"}}},
  {"Sid": "ToScheduler", "Effect": "Allow", "Action": "iam:PassRole",
   "Resource": "${ARN}/floodcast-schedule",
   "Condition": {"StringEquals": {"iam:PassedToService": "scheduler.amazonaws.com"}}}
]}
JSON
)"
echo "user $USER_NAME may deploy with these roles"
echo "done"
