# ---- API Gateway (REST): API keys, per-key throttling and a daily quota in front of the function ----------------
resource "aws_api_gateway_rest_api" "api" {
  count       = var.create_function ? 1 : 0
  name        = "${local.name}-api"
  description = "Handbook RAG: /search and /ask (API key required)"
  endpoint_configuration {
    types = ["REGIONAL"]
  }
}

resource "aws_api_gateway_resource" "proxy" {
  count       = var.create_function ? 1 : 0
  rest_api_id = aws_api_gateway_rest_api.api[0].id
  parent_id   = aws_api_gateway_rest_api.api[0].root_resource_id
  path_part   = "{proxy+}"
}

resource "aws_api_gateway_method" "proxy" {
  count            = var.create_function ? 1 : 0
  rest_api_id      = aws_api_gateway_rest_api.api[0].id
  resource_id      = aws_api_gateway_resource.proxy[0].id
  http_method      = "ANY"
  authorization    = "NONE"
  api_key_required = true
}

resource "aws_api_gateway_integration" "proxy" {
  count                   = var.create_function ? 1 : 0
  rest_api_id             = aws_api_gateway_rest_api.api[0].id
  resource_id             = aws_api_gateway_resource.proxy[0].id
  http_method             = aws_api_gateway_method.proxy[0].http_method
  integration_http_method = "POST"
  type                    = "AWS_PROXY"
  uri                     = aws_lambda_function.api[0].invoke_arn
  timeout_milliseconds    = 29000
}

resource "aws_api_gateway_deployment" "api" {
  count       = var.create_function ? 1 : 0
  rest_api_id = aws_api_gateway_rest_api.api[0].id
  triggers = {
    redeploy = sha1(jsonencode([aws_api_gateway_resource.proxy[0], aws_api_gateway_method.proxy[0],
    aws_api_gateway_integration.proxy[0]]))
  }
  lifecycle {
    create_before_destroy = true
  }
}

resource "aws_api_gateway_stage" "v1" {
  count                = var.create_function ? 1 : 0
  rest_api_id          = aws_api_gateway_rest_api.api[0].id
  deployment_id        = aws_api_gateway_deployment.api[0].id
  stage_name           = "v1"
  xray_tracing_enabled = true
}

resource "aws_api_gateway_method_settings" "all" {
  count       = var.create_function ? 1 : 0
  rest_api_id = aws_api_gateway_rest_api.api[0].id
  stage_name  = aws_api_gateway_stage.v1[0].stage_name
  method_path = "*/*"
  settings {
    metrics_enabled        = true
    throttling_rate_limit  = var.throttle_rate_limit
    throttling_burst_limit = var.throttle_burst_limit
  }
}

resource "aws_api_gateway_api_key" "default" {
  count = var.create_function ? 1 : 0
  name  = "${local.name}-default"
}

resource "aws_api_gateway_usage_plan" "default" {
  count = var.create_function ? 1 : 0
  name  = "${local.name}-default"
  api_stages {
    api_id = aws_api_gateway_rest_api.api[0].id
    stage  = aws_api_gateway_stage.v1[0].stage_name
  }
  throttle_settings {
    rate_limit  = var.throttle_rate_limit
    burst_limit = var.throttle_burst_limit
  }
  quota_settings {
    limit  = var.daily_quota
    period = "DAY"
  }
}

resource "aws_api_gateway_usage_plan_key" "default" {
  count         = var.create_function ? 1 : 0
  key_id        = aws_api_gateway_api_key.default[0].id
  key_type      = "API_KEY"
  usage_plan_id = aws_api_gateway_usage_plan.default[0].id
}

resource "aws_lambda_permission" "apigw" {
  count         = var.create_function ? 1 : 0
  statement_id  = "AllowApiGatewayInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.api[0].function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_api_gateway_rest_api.api[0].execution_arn}/${aws_api_gateway_stage.v1[0].stage_name}/*/*"
}
