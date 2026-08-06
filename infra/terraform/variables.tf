variable "project_name" {
  type    = string
  default = "churnguard"
}

variable "environment" {
  type    = string
  default = "prod"
}

variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "container_image" {
  type        = string
  description = "Docker image URI for the inference API"
  default     = "anasriad8/churnguard-inference-api:latest"
}

variable "cpu" {
  type    = number
  default = 512
}

variable "memory" {
  type    = number
  default = 1024
}

variable "desired_count" {
  type    = number
  default = 1
}

variable "vpc_id" {
  type    = string
  default = ""
}

variable "subnet_ids" {
  type    = list(string)
  default = []
}

variable "auth_enabled" {
  type    = bool
  default = true
}

variable "api_key_ssm_arn" {
  type        = string
  description = "SSM/Secrets Manager ARN for CHURNGUARD_API_KEY (optional)"
  default     = ""
}
