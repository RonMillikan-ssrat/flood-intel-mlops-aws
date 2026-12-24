#!/usr/bin/env bash
# IAM for cloud jobs. Run once by the account owner (an administrator), e.g. in AWS CloudShell,
# after `terraform apply` has created the bucket, the image repository and the log group:
#
#   bash grant_job_roles.sh [USER]       # USER: who launches jobs (default floodintel-claude)
#
# Creates the role job instances run as (floodintel-job, with an instance profile of the same
# name) and lets USER hand that role, and only that role, to instances it launches. Not in
# Terraform so that the user Terraform runs as needs no IAM permissions (ADR 0012). Each
# permission is as narrow as IAM allows; re-running is harmless.
set -euo pipefail

USER_NAME=${1:-floodintel-claude}
REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="floodintel-${ACCOUNT}"
STATUS_BUCKET="floodintel-status-${ACCOUNT}"  # the public status page
ROLE=floodintel-job
REPO_ARN="arn:aws:ecr:${REGION}:${ACCOUNT}:repository/floodintel/floodintel"
LOGS_ARN="arn:aws:logs:${REGION}:${ACCOUNT}:log-group:/floodintel/jobs"

if ! aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" \
    --description "floodintel job instances (infra/aws/grant_job_roles.sh)" \
    --assume-role-policy-document '{"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
      "Principal": {"Service": "ec2.amazonaws.com"}, "Action": "sts:AssumeRole"}]}' >/dev/null
  echo "created role $ROLE"
fi

aws iam put-role-policy --role-name "$ROLE" --policy-name floodintel-job --policy-document "$(cat <<JSON
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "BucketList", "Effect": "Allow", "Action": "s3:ListBucket",
     "Resource": "arn:aws:s3:::${BUCKET}"},
    {"Sid": "BucketObjects", "Effect": "Allow",
     "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
     "Resource": "arn:aws:s3:::${BUCKET}/*"},
    {"Sid": "StatusPage", "Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject"],
     "Resource": "arn:aws:s3:::${STATUS_BUCKET}/*"},
    {"Sid": "StatusPageList", "Effect": "Allow", "Action": "s3:ListBucket",
     "Resource": "arn:aws:s3:::${STATUS_BUCKET}"},
    {"Sid": "RegistryLogin", "Effect": "Allow", "Action": "ecr:GetAuthorizationToken",
     "Resource": "*"},
    {"Sid": "PullImages", "Effect": "Allow",
     "Action": ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer",
                "ecr:BatchCheckLayerAvailability"],
     "Resource": "${REPO_ARN}"},
    {"Sid": "WriteLogs", "Effect": "Allow",
     "Action": ["logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
     "Resource": ["${LOGS_ARN}", "${LOGS_ARN}:*"]}
  ]
}
JSON
)"
echo "role $ROLE: bucket ${BUCKET} (and ${STATUS_BUCKET}), pulls from floodintel/floodintel, writes /floodintel/jobs logs"

if ! aws iam get-instance-profile --instance-profile-name "$ROLE" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$ROLE" >/dev/null
  echo "created instance profile $ROLE"
fi
if ! aws iam get-instance-profile --instance-profile-name "$ROLE" \
  --query "InstanceProfile.Roles[?RoleName=='$ROLE'] | [0].RoleName" --output text | grep -qx "$ROLE"; then
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE" --role-name "$ROLE"
  echo "added role $ROLE to instance profile $ROLE"
fi

# USER may give this role to EC2 instances: nothing else, and no other role
aws iam put-user-policy --user-name "$USER_NAME" --policy-name floodintel-pass-job-role \
  --policy-document "$(cat <<JSON
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "PassJobRoleToEc2", "Effect": "Allow", "Action": "iam:PassRole",
     "Resource": "arn:aws:iam::${ACCOUNT}:role/${ROLE}",
     "Condition": {"StringEquals": {"iam:PassedToService": "ec2.amazonaws.com"}}},
    {"Sid": "ReadJobRole", "Effect": "Allow",
     "Action": ["iam:GetRole", "iam:GetInstanceProfile"],
     "Resource": ["arn:aws:iam::${ACCOUNT}:role/${ROLE}",
                  "arn:aws:iam::${ACCOUNT}:instance-profile/${ROLE}"]}
  ]
}
JSON
)"
echo "user $USER_NAME may launch instances with role $ROLE"
echo "done"
