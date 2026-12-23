variable "project_id" {
  type        = string
  description = "GCP project, e.g. flood-intel-mlops"
}

variable "region" {
  type    = string
  default = "us-central1"
}

variable "zone" {
  type    = string
  default = "us-central1-a"
}

variable "job_machine_type" {
  type        = string
  default     = "e2-standard-32" # 32 vCPU / 128 GiB: 7 scenes at a time (4 cores, <=16 GiB each)
  description = "Spot VM for one job. The project's quota is 32 vCPUs across all regions."
}

variable "job_max_run_hours" {
  type        = number
  default     = 4
  description = "Hard limit: Compute Engine deletes a job VM after this long, whatever it is doing"
}

variable "job_disk_gb" {
  type    = number
  default = 100 # 7 GRDs of ~1 GB at a time, the image (~3 GB), maps
}
