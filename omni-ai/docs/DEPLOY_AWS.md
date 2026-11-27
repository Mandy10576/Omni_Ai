# Deploying OmniAI to AWS (guide – not executed from this repo)

Goal: the same containers as `docker-compose.yml`, on managed services. **Watch costs** – RDS, ElastiCache, NAT gateways and load balancers are not free; delete resources when you finish practising and set an AWS Budget alert first.

## Simplest path: one EC2 instance + Docker Compose (cheapest for a demo)
1. Launch Ubuntu `t3.small`/`t3.medium`; security group: 22 (your IP only), 80/443 (public). **Do not open 8000/8501 publicly.**
2. Install Docker; clone the repo; create `.env` with `GEMINI_API_KEY`, a long random `JWT_SECRET`, `POSTGRES_PASSWORD`, and `CORS_ORIGINS=https://your-domain`.
3. `docker compose up -d --build`.
4. Put **Caddy or Nginx** in front for HTTPS (Let's Encrypt) and proxy `/` → `localhost:8501`, `/api` → `localhost:8000`.

## Managed path: ECS Fargate
| Piece | AWS service |
|---|---|
| Images | **ECR** (`docker build -f docker/Dockerfile`, tag, push) |
| Backend + Frontend | **ECS Fargate** services (2 tasks, same image, different command) behind an **ALB** |
| Database | **RDS PostgreSQL** → `DATABASE_URL=postgresql+psycopg://...` |
| Cache / rate limit / agent memory | **ElastiCache Redis** → `REDIS_URL` |
| Secrets | **Secrets Manager** → injected as task env vars (never baked into images) |
| Uploads + Chroma index | **EFS** volume mounted at `/app/data` (or move vectors to Qdrant Cloud / pgvector) |
| Logs / metrics | **CloudWatch Logs** (stdout), alarms on 5xx and latency |
| HTTPS / domain | **ACM** certificate on the ALB + Route 53 |

Steps: create VPC + private subnets → RDS/Redis in private subnets → push images to ECR → task definitions (secrets from Secrets Manager) → services + ALB listener rules (`/api/*` → backend, default → frontend) → run `curl https://your-domain/api/v1/health`.

## Before going live
- `JWT_SECRET` and DB password are random and only in Secrets Manager.
- `CORS_ORIGINS` is your real domain only.
- Run behind HTTPS; backend not reachable directly from the internet.
- Single backend worker owns agent run state (in-memory) – keep desired count at 1, or move run state to Redis first.
- Set `MAX_UPLOAD_MB`, rate limits, and a budget alarm for LLM spend.
