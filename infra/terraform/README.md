# ChurnGuard Terraform (ECS Fargate + ALB)

Provisions an Application Load Balancer and ECS Fargate service for the ChurnGuard inference API.

## Usage

```bash
cd infra/terraform
terraform init
terraform plan -var="container_image=anasriad8/churnguard-inference-api:latest"
terraform apply -var="container_image=anasriad8/churnguard-inference-api:latest"
```

Set GitHub Actions repository variables after apply:

- `ECS_CLUSTER` = `terraform output -raw ecs_cluster_name`
- `ECS_SERVICE` = `terraform output -raw ecs_service_name`
- `AWS_REGION` = your region

Store `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` (or prefer OIDC) as Actions secrets for automated redeploys.
