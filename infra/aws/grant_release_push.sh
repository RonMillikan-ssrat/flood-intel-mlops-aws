#!/usr/bin/env bash
# Lets this repository's release workflow push the job image to ECR, with no stored keys:
# GitHub gives each workflow run a signed token (OIDC), and AWS exchanges it for short-lived
# credentials of the role floodintel-release, but only for a run of this repository on a
# version tag. Run once by the account owner, e.g. in AWS CloudShell, after `terraform apply`:
#
#   bash grant_release_push.sh [OWNER@OWNER-ID/REPO@REPO-ID]   # default: this repository
#
# The IDs are part of the name GitHub puts in the token for repositories created after
# 2026-07-15 (older ones: OWNER/REPO, unless opted in). They must match, or AWS refuses the
# release workflow's sign-in. To look them up: gh api repos/OWNER/REPO --jq '.owner.id, .id'
# https://docs.github.com/en/actions/reference/security/oidc#immutable-subject-claims
#
# Re-running is harmless.
set -euo pipefail

REPO=${1:-RonMillikan-ssrat@158082570/flood-intel-mlops-aws@1509345693}
REGION=us-east-1
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ROLE=floodintel-release
PROVIDER="token.actions.githubusercontent.com"
PROVIDER_ARN="arn:aws:iam::${ACCOUNT}:oidc-provider/${PROVIDER}"
REPO_ARN="arn:aws:ecr:${REGION}:${ACCOUNT}:repository/floodintel/floodintel"

if ! aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$PROVIDER_ARN" >/dev/null 2>&1; then
  # AWS verifies GitHub's certificate itself; the thumbprints are required by the API only
  aws iam create-open-id-connect-provider --url "https://${PROVIDER}" \
    --client-id-list sts.amazonaws.com \
    --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 1c58a3a8518e8759bf075b76b750d4f2df264fcd >/dev/null
  echo "created OIDC provider ${PROVIDER}"
fi

TRUST=$(cat <<JSON
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "${PROVIDER_ARN}"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": {"${PROVIDER}:aud": "sts.amazonaws.com"},
      "StringLike": {"${PROVIDER}:sub": "repo:${REPO}:ref:refs/tags/v*"}
    }
  }]
}
JSON
)
if aws iam get-role --role-name "$ROLE" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$ROLE" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$ROLE" --max-session-duration 3600 \
    --description "release workflow of ${REPO}: push images (infra/aws/grant_release_push.sh)" \
    --assume-role-policy-document "$TRUST" >/dev/null
  echo "created role $ROLE"
fi

aws iam put-role-policy --role-name "$ROLE" --policy-name floodintel-release --policy-document "$(cat <<JSON
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "RegistryLogin", "Effect": "Allow", "Action": "ecr:GetAuthorizationToken",
     "Resource": "*"},
    {"Sid": "PushImages", "Effect": "Allow",
     "Action": ["ecr:BatchCheckLayerAvailability", "ecr:InitiateLayerUpload",
                "ecr:UploadLayerPart", "ecr:CompleteLayerUpload", "ecr:PutImage",
                "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"],
     "Resource": "${REPO_ARN}"}
  ]
}
JSON
)"
echo "role ${ROLE}: runs of ${REPO} on tags v* may push to floodintel/floodintel"
echo "role ARN: arn:aws:iam::${ACCOUNT}:role/${ROLE}"
