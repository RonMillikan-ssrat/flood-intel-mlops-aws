# Phase 7 (ADR 0009): what a cloud mapping job needs, and nothing that runs when no job does.
#
#   bucket        gs://<project>-floodintel: models/, maps/, runs/
#   images        Artifact Registry repository for the floodintel image
#   job account   service account the job VMs run as (roles: grant_job_roles.sh, see below)
#   network       own VPC, no inbound traffic at all; VMs reach the internet for ICEYE data
#   job template  spot VM that runs `floodintel cloud map`, then deletes itself
#
# Job VMs are not Terraform resources: scripts/gcp_job.sh creates one per job from the
# template. Between jobs the bill is the bucket and the images (cents a month).

locals {
  bucket     = "${var.project_id}-floodintel"
  image_repo = "${var.region}-docker.pkg.dev/${var.project_id}/floodintel"
  labels     = { app = "floodintel", managed-by = "terraform" }
}

resource "google_project_service" "apis" {
  for_each = toset([
    "artifactregistry.googleapis.com",
    "compute.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com", # release workflow: short-lived tokens for its account
    "logging.googleapis.com",
    "storage.googleapis.com",
    "sts.googleapis.com", # release workflow: GitHub token -> Google token
  ])
  service            = each.value
  disable_on_destroy = false # other things in the project may use them
}

# ------------------------------------------------------------------ storage

resource "google_storage_bucket" "data" {
  name                        = local.bucket
  location                    = var.region # same region as the VMs: no transfer charges
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  labels                      = local.labels
  force_destroy               = false # `terraform destroy` refuses while maps are in it
  soft_delete_policy {
    retention_duration_seconds = 604800 # 7 days to undo a deletion
  }
}

resource "google_artifact_registry_repository" "images" {
  repository_id = "floodintel"
  location      = var.region
  format        = "DOCKER"
  labels        = local.labels
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }
  cleanup_policies {
    id     = "delete-old"
    action = "DELETE"
    condition {
      tag_state  = "UNTAGGED" # release images (tagged X.Y.Z, sha-…) are never deleted
      older_than = "2592000s" # 30 days, unless among the 5 most recent
    }
  }
  depends_on = [google_project_service.apis]
}

# ------------------------------------------------------------------ identity

resource "google_service_account" "job" {
  account_id   = "floodintel-job"
  display_name = "floodintel cloud mapping jobs"
  description  = "Job VMs. Roles are granted by infra/gcp/grant_job_roles.sh (owner)."
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "release" {
  account_id   = "floodintel-release"
  display_name = "floodintel release workflow"
  description  = "GitHub release workflow pushes images. Access: infra/gcp/grant_release_push.sh (owner)."
  depends_on   = [google_project_service.apis]
}

# ------------------------------------------------------------------ network

resource "google_compute_network" "vpc" {
  name                    = "floodintel"
  auto_create_subnetworks = false
  depends_on              = [google_project_service.apis]
}

resource "google_compute_subnetwork" "jobs" {
  name                     = "floodintel-jobs"
  network                  = google_compute_network.vpc.id
  region                   = var.region
  ip_cidr_range            = "10.10.0.0/24"
  private_ip_google_access = true
}

# No firewall rules: a VPC denies all inbound traffic unless a rule allows it, and allows all
# outbound. Nothing listens for anyone; logs and results go out to Cloud Logging and the bucket.

# ------------------------------------------------------------------ the job VM

data "google_compute_image" "cos" {
  family  = "cos-stable"
  project = "cos-cloud"
}

resource "google_compute_instance_template" "job" {
  name_prefix  = "floodintel-job-"
  machine_type = var.job_machine_type
  labels       = local.labels
  description  = "Spot VM: pulls the image, runs floodintel cloud map, deletes itself."

  scheduling {
    provisioning_model          = "SPOT"
    preemptible                 = true
    automatic_restart           = false
    on_host_maintenance         = "TERMINATE"
    instance_termination_action = "DELETE" # preempted or over time: gone, nothing left billed
    max_run_duration {
      seconds = var.job_max_run_hours * 3600
    }
  }

  disk {
    source_image = data.google_compute_image.cos.self_link
    disk_type    = "pd-balanced"
    disk_size_gb = var.job_disk_gb
    auto_delete  = true
    boot         = true
  }

  network_interface {
    subnetwork = google_compute_subnetwork.jobs.id
    access_config {} # ephemeral public IP, outbound only (ICEYE's data is on AWS S3)
  }

  service_account {
    email  = google_service_account.job.email
    scopes = ["cloud-platform"] # what it may do is limited by its IAM roles
  }

  shielded_instance_config {
    enable_secure_boot = true
  }

  metadata = {
    google-logging-enabled = "true" # container logs to Cloud Logging
    startup-script = templatefile("${path.module}/startup.sh.tftpl", {
      registry = "${var.region}-docker.pkg.dev"
    })
    # set per job by scripts/gcp_job.sh: floodintel-image, floodintel-args
  }

  lifecycle {
    create_before_destroy = true
  }
}
