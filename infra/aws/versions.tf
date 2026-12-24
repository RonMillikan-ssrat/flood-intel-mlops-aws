terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
  # bucket from bootstrap/; `terraform init -backend-config=bucket=floodintel-tfstate-<account>`
  backend "s3" {
    key          = "floodintel/terraform.tfstate"
    region       = "us-east-1"
    use_lockfile = true # a lock object next to the state: no DynamoDB table needed
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = { app = "floodintel", managed-by = "terraform" }
  }
}
