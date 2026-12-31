output "api_url" {
  value = aws_lambda_function_url.api.function_url
}

output "image_repository" {
  value = aws_ecr_repository.floodcast.repository_url
}
