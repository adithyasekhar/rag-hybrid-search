output "api_url" {
  value = var.create_function ? "${aws_api_gateway_stage.v1[0].invoke_url}/" : null
}

output "api_key" {
  description = "terraform output -raw api_key"
  value       = var.create_function ? aws_api_gateway_api_key.default[0].value : null
  sensitive   = true
}

output "index_bucket" {
  value = aws_s3_bucket.index.bucket
}

output "index_s3_uri" {
  value = "s3://${aws_s3_bucket.index.bucket}/${var.index_prefix}/"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "databricks_token_secret_arn" {
  value = length(aws_secretsmanager_secret.databricks_token) > 0 ? aws_secretsmanager_secret.databricks_token[0].arn : null
}

output "github_deploy_role_arn" {
  description = "Set as the AWS_DEPLOY_ROLE_ARN variable in the GitHub repository."
  value       = aws_iam_role.github_deploy.arn
}
