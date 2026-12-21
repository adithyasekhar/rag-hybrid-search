# ---- The API: one container-image Lambda function (FastAPI behind the Lambda Web Adapter) ------------------
resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.name}-api"
  retention_in_days = var.log_retention_days
}

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "api" {
  name_prefix        = "${local.name}-api-"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

locals {
  bedrock_embedding_model = startswith(var.embedder, "bedrock:") ? trimprefix(var.embedder, "bedrock:") : ""
  bedrock_rerank_model    = startswith(var.reranker, "bedrock:") ? trimprefix(var.reranker, "bedrock:") : ""
}

data "aws_iam_policy_document" "api" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.api.arn}:*"]
  }

  statement {
    sid       = "ReadIndex"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.index.arn}/${var.index_prefix}/*"]
  }

  statement {
    sid       = "ListIndex"
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.index.arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values   = ["${var.index_prefix}/*"]
    }
  }

  # Claude in Amazon Bedrock (bedrock-mantle endpoint). The docs scope this action to model ARNs; narrow the
  # resource once your account's model ARNs are confirmed in the Bedrock console.
  statement {
    sid       = "ClaudeOnBedrock"
    actions   = ["bedrock-mantle:CreateInference"]
    resources = ["*"]
  }

  dynamic "statement" {
    for_each = local.bedrock_embedding_model != "" ? [1] : []
    content {
      sid       = "TitanEmbeddings"
      actions   = ["bedrock:InvokeModel"]
      resources = ["arn:${local.partition}:bedrock:${var.region}::foundation-model/${local.bedrock_embedding_model}"]
    }
  }

  dynamic "statement" {
    for_each = local.bedrock_rerank_model != "" ? [1] : []
    content {
      sid       = "BedrockRerankApi"
      actions   = ["bedrock:Rerank"]
      resources = ["*"] # the Rerank action has no resource type; the model is authorized by the next statement
    }
  }

  dynamic "statement" {
    for_each = local.bedrock_rerank_model != "" ? [1] : []
    content {
      sid       = "BedrockRerankModel"
      actions   = ["bedrock:InvokeModel"]
      resources = ["arn:${local.partition}:bedrock:${var.region}::foundation-model/${local.bedrock_rerank_model}"]
    }
  }

  dynamic "statement" {
    for_each = aws_secretsmanager_secret.databricks_token
    content {
      sid       = "DatabricksToken"
      actions   = ["secretsmanager:GetSecretValue"]
      resources = [statement.value.arn]
    }
  }
}

resource "aws_iam_role_policy" "api" {
  role   = aws_iam_role.api.id
  policy = data.aws_iam_policy_document.api.json
}

resource "aws_lambda_function" "api" {
  count         = var.create_function ? 1 : 0
  function_name = "${local.name}-api"
  role          = aws_iam_role.api.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = var.lambda_memory_mb
  timeout       = 60
  ephemeral_storage {
    size = 2048 # the index is copied to /tmp at cold start
  }
  reserved_concurrent_executions = var.max_concurrency

  environment {
    variables = merge({
      RAG_AUTH             = "api_gateway" # keys + throttling are enforced by the usage plan in apigw.tf
      RAG_INDEX_S3_URI     = "s3://${aws_s3_bucket.index.bucket}/${var.index_prefix}/"
      RAG_INDEX_DIR        = "/tmp/index"
      RAG_EMBEDDER         = var.embedder
      RAG_RERANKER         = var.reranker
      RAG_MIN_RERANK_SCORE = tostring(var.min_rerank_score)
      RAG_LLM              = "bedrock"
      RAG_BEDROCK_REGION   = var.region
      RAG_BEDROCK_ROUTES   = "smart=${var.bedrock_answer_model},open-weights=${var.bedrock_verify_model}"
      AWS_LWA_PORT         = "8000"
      HOME                 = "/tmp"
      OMP_NUM_THREADS      = "2"
      }, length(aws_secretsmanager_secret.databricks_token) > 0 ? {
      DATABRICKS_HOST             = var.databricks_host
      DATABRICKS_TOKEN_SECRET_ARN = aws_secretsmanager_secret.databricks_token[0].arn
    } : {})
  }

  logging_config {
    log_format = "Text"
    log_group  = aws_cloudwatch_log_group.api.name
  }

  tracing_config {
    mode = "Active"
  }

  depends_on = [aws_iam_role_policy.api]
}

resource "aws_iam_role_policy_attachment" "xray" {
  role       = aws_iam_role.api.name
  policy_arn = "arn:${local.partition}:iam::aws:policy/AWSXRayDaemonWriteAccess"
}
