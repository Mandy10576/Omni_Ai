#!/usr/bin/env bash
# Run ON the Ubuntu EC2 instance (as the ubuntu user) from the repo root:  bash docker/ec2-setup.sh
set -euo pipefail

if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
  echo "Docker installed. Log out and back in (or run 'newgrp docker'), then re-run this script."
  exit 0
fi

if [ ! -f .env ]; then
  cp .env.example .env
  sed -i "s|^JWT_SECRET=.*|JWT_SECRET=$(openssl rand -hex 32)|" .env
  {
    echo "POSTGRES_PASSWORD=$(openssl rand -hex 16)"
    echo "DOMAIN=your-domain.example.com"
  } >> .env
  echo "Created .env. Edit it now: set GEMINI_API_KEY and DOMAIN, then re-run this script."
  exit 0
fi

grep -q '^DOMAIN=your-domain' .env && { echo "Set DOMAIN in .env first."; exit 1; }
grep -qE '^GEMINI_API_KEY=.+' .env || { echo "Set GEMINI_API_KEY in .env first."; exit 1; }

docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps
echo "Done. Open https://$(grep '^DOMAIN=' .env | cut -d= -f2)"
