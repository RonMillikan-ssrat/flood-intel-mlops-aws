variable "region" {
  type        = string
  default     = "us-east-1"
  description = "us-east-1: where ICEYE's open data and NOAA's National Water Model are stored"
}

variable "job_instance_type" {
  type        = string
  default     = "m7i.8xlarge" # 32 vCPU / 128 GiB: 7 scenes at a time (4 cores, <=16 GiB each)
  description = "Spot instance for one job. Needs a spot vCPU quota of at least its vCPUs."
}

variable "job_max_run_hours" {
  type        = number
  default     = 4
  description = "Hard limit: a job instance shuts down, and so terminates, after this long"
}

variable "job_disk_gb" {
  type    = number
  default = 100 # 7 GRDs of ~1 GB at a time, the image (~3 GB), maps
}

variable "log_retention_days" {
  type    = number
  default = 30
}
