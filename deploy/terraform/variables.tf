variable "project" {
  description = "Name prefix for every resource."
  type        = string
  default     = "handbook-rag"
}

variable "region" {
  type    = string
  default = "us-east-2"
}

variable "aws_profile" {
  description = "AWS CLI profile for local applies; null in CI (OIDC credentials come from the environment)."
  type        = string
  default     = null
}

variable "image_tag" {
  description = "Tag of the API image in this stack's ECR repository (scripts/deploy.ps1 pushes the git SHA)."
  type        = string
  default     = "latest"
}

variable "create_function" {
  description = "false on the very first apply, before an image exists in ECR."
  type        = bool
  default     = true
}

variable "index_prefix" {
  description = "S3 prefix the API loads its index from, e.g. handbook/contextual-v1."
  type        = string
  default     = "handbook/contextual-v1"
}

variable "embedder" {
  description = "Must match the index: databricks:databricks-gte-large-en (needs the Databricks token secret) or bedrock:amazon.titan-embed-text-v2:0."
  type        = string
  default     = "databricks:databricks-gte-large-en"
}

variable "databricks_host" {
  description = "Databricks workspace URL, when the embedder is databricks:*."
  type        = string
  default     = ""
}

variable "bedrock_answer_model" {
  type    = string
  default = "anthropic.claude-opus-5-5"
}

variable "bedrock_verify_model" {
  type    = string
  default = "anthropic.claude-opus-5-5"
}

variable "reranker" {
  description = "Reranker baked into the image (/models/reranker) or bedrock:<model id>, e.g. bedrock:cohere.rerank-v3-5:0."
  type        = string
  default     = "/models/reranker"
}

variable "min_rerank_score" {
  description = "Decline threshold on the reranker's scale: -4 for the MiniLM cross-encoder, about 0.05 for Bedrock Rerank."
  type        = number
  default     = -4
}

variable "lambda_memory_mb" {
  description = "Memory (and with it CPU) for the API function. The CPU reranker needs about 3 GB to stay under 2 s."
  type        = number
  default     = 3008
}

variable "max_concurrency" {
  description = "Reserved concurrency: a hard cap on parallel invocations, and so on spend."
  type        = number
  default     = 5
}

variable "throttle_rate_limit" {
  description = "API Gateway steady-state requests per second for the API key."
  type        = number
  default     = 2
}

variable "throttle_burst_limit" {
  type    = number
  default = 5
}

variable "daily_quota" {
  description = "Requests per day per API key."
  type        = number
  default     = 500
}

variable "log_retention_days" {
  type    = number
  default = 14
}

variable "github_repo" {
  description = "owner/name allowed to deploy through GitHub Actions OIDC."
  type        = string
  default     = "adithyasekhar/rag-hybrid-search"
}

variable "create_github_oidc_provider" {
  description = "An AWS account has one OIDC provider per URL: set false if token.actions.githubusercontent.com already exists."
  type        = bool
  default     = true
}

variable "alert_email" {
  description = "If set: an SNS topic with this subscriber for alarms, and a monthly budget alert."
  type        = string
  default     = ""
}

variable "monthly_budget_usd" {
  type    = number
  default = 10
}
