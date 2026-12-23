output "bucket" {
  value = "gs://${google_storage_bucket.data.name}"
}

output "image_repository" {
  value = local.image_repo
}

output "job_service_account" {
  value = google_service_account.job.email
}

output "release_service_account" {
  value = google_service_account.release.email
}

output "job_template" {
  value = google_compute_instance_template.job.self_link
}

output "zone" {
  value = var.zone
}
