output "account" {
  value = local.account
}

output "bucket" {
  value = "s3://${aws_s3_bucket.data.bucket}"
}

output "image_repository" {
  value = aws_ecr_repository.floodintel.repository_url
}

output "launch_template" {
  value = aws_launch_template.job.name
}

output "subnets" {
  value       = aws_subnet.jobs[*].id
  description = "one per zone; aws_job.sh tries them in turn when a zone has no spot capacity"
}

output "log_group" {
  value = aws_cloudwatch_log_group.jobs.name
}

output "status_bucket" {
  value = "s3://${aws_s3_bucket.status.bucket}"
}

output "status_url" {
  value       = "https://${aws_s3_bucket.status.bucket_regional_domain_name}/widget.html"
  description = "the status page; widget.js and widget.css next to it go into your own site"
}
