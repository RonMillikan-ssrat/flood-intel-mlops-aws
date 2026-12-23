terraform {
  required_version = ">= 1.9"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }
  # bucket from bootstrap/; set with `terraform init -backend-config=bucket=<project>-tfstate`
  backend "gcs" {
    prefix = "floodintel"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}
