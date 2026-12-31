terraform {
  required_version = ">= 1.10"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.75"
    }
  }
  # A state of its own: nothing here can touch the water-mapping jobs in infra/aws
  backend "s3" {
    key          = "forecast/terraform.tfstate"
    region       = "us-east-1"
    use_lockfile = true
  }
}

provider "aws" {
  region = "us-east-1" # where NOAA's forecast files are: reading them there costs nothing
  default_tags {
    tags = { app = "floodintel", part = "forecast", managed-by = "terraform" }
  }
}
