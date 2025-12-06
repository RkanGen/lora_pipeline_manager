# Makefile for LoRA/SFT Pipeline Manager

.PHONY: help setup build start stop restart logs clean test deploy-model

# Default target
help:
	@echo "LoRA/SFT Pipeline Manager - Available Commands"
	@echo "================================================"
	@echo "setup          - Initial setup (run once)"
	@echo "build          - Build Docker images"
	@echo "start          - Start all services"
	@echo "stop           - Stop all services"
	@echo "restart        - Restart all services"
	@echo "logs           - View logs from all services"
	@echo "logs-api       - View API logs"
	@echo "logs-worker    - View worker logs"
	@echo "logs-mlflow    - View MLflow logs"
	@echo "clean          - Stop and remove all containers and volumes"
	@echo "test           - Run example training job"
	@echo "shell-api      - Access API container shell"
	@echo "shell-worker   - Access worker container shell"
	@echo "status         - Check service status"
	@echo "gpu-monitor    - Monitor GPU usage"

# Initial setup
setup:
	@echo "Running initial setup..."
	@chmod +x setup.sh
	@./setup.sh

# Build Docker images
build:
	@echo "Building Docker images..."
	docker-compose build

# Start all services
start:
	@echo "Starting services..."
	docker-compose up -d
	@echo "Services started. Access:"
	@echo "  - MLflow UI:  http://localhost:5000"
	@echo "  - API Docs:   http://localhost:8000/docs"
	@echo "  - MinIO:      http://localhost:9001"

# Stop all services
stop:
	@echo "Stopping services..."
	docker-compose stop

# Restart services
restart: stop start

# View logs
logs:
	docker-compose logs -f

logs-api:
	docker-compose logs -f api

logs-worker:
	docker-compose logs -f worker

logs-mlflow:
	docker-compose logs -f mlflow

# Clean everything
clean:
	@echo "Stopping and removing all containers and volumes..."
	@read -p "This will delete all data. Continue? [y/N] " -n 1 -r; \
	echo; \
	if [[ $$REPLY =~ ^[Yy]$$ ]]; then \
		docker-compose down -v; \
		rm -rf data/datasets/* outputs/* logs/*; \
		echo "Cleanup complete."; \
	else \
		echo "Cleanup cancelled."; \
	fi

# Run test training
test:
	@echo "Running example training..."
	python examples/run_training.py

# Access container shells
shell-api:
	docker-compose exec api bash

shell-worker:
	docker-compose exec worker bash

# Check status
status:
	@echo "Service Status:"
	@docker-compose ps
	@echo ""
	@echo "Health Checks:"
	@curl -sf http://localhost:8000/health && echo "✓ API: healthy" || echo "✗ API: unhealthy"
	@curl -sf http://localhost:5000/health && echo "✓ MLflow: healthy" || echo "✗ MLflow: unhealthy"
	@curl -sf http://localhost:9000/minio/health/live && echo "✓ MinIO: healthy" || echo "✗ MinIO: unhealthy"

# Monitor GPU
gpu-monitor:
	watch -n 1 nvidia-smi

# Install Python dependencies locally (for development)
install-dev:
	pip install -r requirements.txt

# Format code
format:
	black src/ examples/
	isort src/ examples/

# Lint code
lint:
	flake8 src/ examples/
	mypy src/

# Create backup
backup:
	@echo "Creating backup..."
	@mkdir -p backups
	@timestamp=$$(date +%Y%m%d_%H%M%S); \
	tar -czf backups/backup_$$timestamp.tar.gz \
		data/ outputs/ mlruns/ config.yaml
	@echo "Backup created in backups/"

# Deploy model for inference
deploy-model:
	@echo "Enter model URI (e.g., models:/gpt2-lora-sentiment/1):"
	@read model_uri; \
	python src/deployment/deploy.py $$model_uri gpt2-medium 8001