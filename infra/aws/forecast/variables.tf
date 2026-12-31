variable "image_digest" {
  type        = string
  description = "sha256:... of the pushed floodcast image (scripts/forecast_deploy.sh fills it in)"
  validation {
    condition     = can(regex("^sha256:[0-9a-f]{64}$", var.image_digest))
    error_message = "A digest, not a tag: sha256 and 64 hexadecimal digits."
  }
}

variable "model_sha256" {
  type        = string
  default     = "7f0cee2e0e58f188133374d209f1bd829f43de5f596501b7d22c9b47b240f2d3"
  description = "The model that was tested in ADR 0018. The daily run loads no other."
}

variable "alarm_email" {
  type        = string
  default     = ""
  description = "Where to write when a daily run fails or does not happen. Empty: nobody is told."
}
