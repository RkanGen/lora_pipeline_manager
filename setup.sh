#!/bin/bash

# LoRA/SFT Pipeline Manager Setup Script
# This script sets up the entire system including Docker containers
# Usage: ./setup.sh [--skip-build] [--no-gpu]

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Flags
SKIP_BUILD=false
NO_GPU=false

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --no-gpu)
            NO_GPU=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./setup.sh [--skip-build] [--no-gpu]"
            exit 1
            ;;
    esac
done

echo -e "${BLUE}=========================================="
echo "LoRA/SFT Pipeline Manager Setup"
echo -e "==========================================${NC}"
echo ""

# Function to print colored output
print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} $1"
}

# Check prerequisites
echo -e "${BLUE}Checking prerequisites...${NC}"

if ! command -v docker &> /dev/null; then
    print_error "Docker is not installed. Please install Docker first."
    echo "Visit: https://docs.docker.com/get-docker/"
    exit 1
fi
print_success "Docker is installed"

if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    print_error "Docker Compose is not installed. Please install Docker Compose first."
    echo "Visit: https://docs.docker.com/compose/install/"
    exit 1
fi
print_success "Docker Compose is installed"

# Check Docker daemon
if ! docker info &> /dev/null; then
    print_error "Docker daemon is not running. Please start Docker first."
    exit 1
fi
print_success "Docker daemon is running"

# Check for NVIDIA Docker (optional but recommended for GPU)
if [ "$NO_GPU" = false ]; then
    if command -v nvidia-smi &> /dev/null; then
        print_success "NVIDIA GPU detected"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | while IFS=',' read -r name memory; do
            echo "  - $name (${memory})"
        done
        
        # Check nvidia-docker
        if docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
            print_success "NVIDIA Docker runtime is working"
        else
            print_warning "NVIDIA Docker runtime not working properly"
            print_info "GPU training may not work. Consider installing nvidia-docker2"
        fi
    else
        print_warning "No NVIDIA GPU detected. Training will run on CPU (very slow)."
        read -p "Continue anyway? (y/n) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi
else
    print_info "GPU support disabled (--no-gpu flag)"
fi

# Check disk space
echo ""
echo -e "${BLUE}Checking disk space...${NC}"
available_space=$(df -BG . | tail -1 | awk '{print $4}' | sed 's/G//')
if [ "$available_space" -lt 50 ]; then
    print_warning "Less than 50GB free disk space available (${available_space}GB)"
    print_info "Recommended: 50GB+ for models, datasets, and artifacts"
else
    print_success "Sufficient disk space available (${available_space}GB)"
fi

# Create .env file if it doesn't exist
echo ""
echo -e "${BLUE}Setting up environment configuration...${NC}"
if [ ! -f .env ]; then
    print_info "Creating .env file from .env.example"
    cp .env.example .env
    print_success ".env file created"
    print_warning "Please review and update .env with your settings"
else
    print_info ".env file already exists"
fi

# Create necessary directories
echo ""
echo -e "${BLUE}Creating directories...${NC}"
directories=(
    "data/datasets"
    "data/.cache"
    "outputs"
    "logs"
    "mlruns"
    "checkpoints"
)

for dir in "${directories[@]}"; do
    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        print_success "Created $dir/"
    else
        print_info "$dir/ already exists"
    fi
done

# Create .gitkeep files
for dir in "${directories[@]}"; do
    touch "$dir/.gitkeep"
done

# Build Docker images
if [ "$SKIP_BUILD" = false ]; then
    echo ""
    echo -e "${BLUE}Building Docker images...${NC}"
    print_info "This may take 10-15 minutes on first run"
    
    if docker-compose build; then
        print_success "Docker images built successfully"
    else
        print_error "Failed to build Docker images"
        exit 1
    fi
else
    print_info "Skipping Docker build (--skip-build flag)"
fi

# Start infrastructure services first
echo ""
echo -e "${BLUE}Starting infrastructure services...${NC}"
print_info "Starting PostgreSQL and MinIO..."

docker-compose up -d postgres minio

# Wait for services to be healthy
echo ""
echo -e "${BLUE}Waiting for services to be ready...${NC}"
print_info "This may take 30-60 seconds..."

# Wait for PostgreSQL
echo -n "PostgreSQL: "
for i in {1..30}; do
    if docker-compose exec -T postgres pg_isready -U mlflow &> /dev/null; then
        print_success "Ready"
        break
    fi
    echo -n "."
    sleep 2
done

# Wait for MinIO
echo -n "MinIO: "
for i in {1..30}; do
    if curl -sf http://localhost:9000/minio/health/live &> /dev/null; then
        print_success "Ready"
        break
    fi
    echo -n "."
    sleep 2
done

# Create MinIO bucket
echo ""
echo -e "${BLUE}Setting up MinIO bucket...${NC}"
if docker-compose up -d minio-create-bucket; then
    sleep 5
    print_success "MinIO bucket created"
else
    print_warning "MinIO bucket creation failed (may already exist)"
fi

# Start MLflow
echo ""
echo -e "${BLUE}Starting MLflow server...${NC}"
docker-compose up -d mlflow

# Wait for MLflow
echo -n "MLflow: "
for i in {1..60}; do
    if curl -sf http://localhost:5000/health &> /dev/null; then
        print_success "Ready"
        break
    fi
    echo -n "."
    sleep 2
done

# Start API and worker
echo ""
echo -e "${BLUE}Starting API and worker services...${NC}"
docker-compose up -d api worker

sleep 10

# Final health checks
echo ""
echo -e "${BLUE}Performing health checks...${NC}"

# Check API
if curl -sf http://localhost:8000/health &> /dev/null; then
    print_success "API is healthy"
else
    print_error "API is not responding"
fi

# Check MLflow
if curl -sf http://localhost:5000/health &> /dev/null; then
    print_success "MLflow is healthy"
else
    print_error "MLflow is not responding"
fi

# Check MinIO
if curl -sf http://localhost:9000/minio/health/live &> /dev/null; then
    print_success "MinIO is healthy"
else
    print_error "MinIO is not responding"
fi

# Check PostgreSQL
if docker-compose exec -T postgres pg_isready -U mlflow &> /dev/null; then
    print_success "PostgreSQL is healthy"
else
    print_error "PostgreSQL is not responding"
fi

echo ""
echo -e "${GREEN}=========================================="
echo "Setup Complete!"
echo -e "==========================================${NC}"
echo ""
echo -e "${BLUE}Services:${NC}"
echo "  📊 MLflow UI:     http://localhost:5000"
echo "  🗄️  MinIO Console: http://localhost:9001"
echo "     Username: minioadmin"
echo "     Password: minioadmin"
echo "  🚀 API Server:    http://localhost:8000"
echo "  📚 API Docs:      http://localhost:8000/docs"
echo ""

echo -e "${BLUE}Quick Commands:${NC}"
echo "  View all logs:    ${GREEN}docker-compose logs -f${NC}"
echo "  View API logs:    ${GREEN}docker-compose logs -f api${NC}"
echo "  View worker logs: ${GREEN}docker-compose logs -f worker${NC}"
echo "  Stop services:    ${GREEN}docker-compose stop${NC}"
echo "  Start services:   ${GREEN}docker-compose start${NC}"
echo "  Check status:     ${GREEN}make status${NC}"
echo ""

echo -e "${BLUE}Next Steps:${NC}"
echo "  1. Visit ${GREEN}http://localhost:8000/docs${NC} to explore the API"
echo "  2. Visit ${GREEN}http://localhost:5000${NC} to view MLflow experiments"
echo "  3. Run ${GREEN}python examples/run_training.py${NC} to start training"
echo "  4. Check ${GREEN}README.md${NC} for detailed documentation"
echo ""

echo -e "${YELLOW}Important:${NC}"
echo "  - Review and update ${GREEN}.env${NC} file with your settings"
echo "  - Change default passwords in production!"
echo "  - Check ${GREEN}config.yaml${NC} for training configuration"
echo ""

# Create a quick test script
cat > quick_test.sh << 'EOF'
#!/bin/bash
echo "Testing API health..."
curl http://localhost:8000/health
echo -e "\n\nListing datasets..."
curl http://localhost:8000/datasets/list
echo -e "\n\nTest completed!"
EOF
chmod +x quick_test.sh

print_success "Created quick_test.sh for testing"
echo ""
echo "Run ${GREEN}./quick_test.sh${NC} to verify the installation"
echo ""