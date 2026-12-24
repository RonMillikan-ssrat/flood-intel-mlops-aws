# Step 0, applied once: the bucket that holds the main configuration's Terraform state.
# Its own state stays local (bootstrap/terraform.tfstate, not committed): it describes one
# bucket, which can be re-imported (`terraform import`) if the file is lost.

terraform {
  required_version = ">= 1.10" # S3 backend locking without DynamoDB (use_lockfile)
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
}

variable "region" {
  type    = string
  default = "us-east-1"
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { app = "floodintel", managed-by = "terraform" }
  }
}

data "aws_caller_identity" "me" {}

resource "aws_s3_bucket" "tfstate" {
  bucket = "floodintel-tfstate-${data.aws_caller_identity.me.account_id}" # names are global
}

resource "aws_s3_bucket_public_access_block" "tfstate" {
  bucket                  = aws_s3_bucket.tfstate.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "tfstate" {
  bucket = aws_s3_bucket.tfstate.id
  versioning_configuration {
    status = "Enabled" # an earlier state can be restored after a bad apply
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "tfstate" {
  bucket = aws_s3_bucket.tfstate.id
  rule {
    id     = "old-state-versions"
    status = "Enabled"
    filter {}
    noncurrent_version_expiration {
      newer_noncurrent_versions = 10
      noncurrent_days           = 1
    }
  }
}

output "state_bucket" {
  value = aws_s3_bucket.tfstate.bucket
}
