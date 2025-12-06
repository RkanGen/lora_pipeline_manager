# Quick Start Guide - LoRA/SFT Pipeline Manager

Get your LoRA fine-tuning pipeline running in 10 minutes!

## Prerequisites

- Docker & Docker Compose installed
- NVIDIA GPU with CUDA support (optional, but recommended)
- 16GB+ RAM
- 50GB+ disk space

## 🚀 5-Step Setup

### Step 1: Clone and Setup (2 minutes)

```bash

# Run automated setup
chmod +x setup.sh
./setup.sh
```

The setup script will:
- ✓ Create required directories
- ✓ Build Docker images
- ✓ Start all services
- ✓ Initialize MLflow and MinIO
- ✓ Health check all components

### Step 2: Verify Installation (1 minute)

```bash
# Check all services are running
make status

# Expected output:
# ✓ API: healthy
# ✓ MLflow: healthy
# ✓ MinIO: healthy
```

Visit:
- **MLflow UI**: http://localhost:5000
- **API Docs**: http://localhost:8000/docs
- **MinIO**: http://localhost:9001 (minioadmin/minioadmin)

### Step 3: Run Your First Training (5 minutes)

#### Option A: Using Python

```python
# quick_test.py
import requests
import time

API_URL = "http://localhost:8000"

# Configure training
config = {
    "run_name": "my-first-lora",
    "dataset_name": "imdb",
    "use_lora": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "num_epochs": 1,
    "batch_size": 4,
    "max_samples": 100,  # Quick test with 100 samples
    "use_4bit": True,
    "tags": {"test": "quickstart"}
}

# Start training
response = requests.post(f"{API_URL}/training/start", json=config)
job_id = response.json()["job_id"]
print(f"Training started: {job_id}")

# Monitor progress
while True:
    status = requests.get(f"{API_URL}/training/jobs/{job_id}").json()
    print(f"Status: {status['status']}")
    
    if status["status"] in ["completed", "failed"]:
        print(f"Final status: {status}")
        break
    
    time.sleep(10)
```

Run it:
```bash
python quick_test.py
```

#### Option B: Using cURL

```bash
# Start training
curl -X POST http://localhost:8000/training/start \
  -H "Content-Type: application/json" \
  -d '{
    "run_name": "my-first-lora",
    "dataset_name": "imdb",
    "use_lora": true,
    "lora_r": 16,
    "num_epochs": 1,
    "max_samples": 100
  }'

# Check status (replace JOB_ID with your job ID)
curl http://localhost:8000/training/jobs/{JOB_ID}
```

### Step 4: View Results in MLflow (1 minute)

1. Open http://localhost:5000
2. Click on your experiment (default: "lora-finetuning")
3. See your run with all metrics and plots
4. Download artifacts (model, plots, configs)

### Step 5: Compare Runs (1 minute)

Run a second training with different hyperparameters:

```python
config_2 = {
    "run_name": "higher-rank-lora",
    "dataset_name": "imdb",
    "use_lora": True,
    "lora_r": 32,  # Higher rank
    "lora_alpha": 64,
    "num_epochs": 1,
    "max_samples": 100
}

requests.post(f"{API_URL}/training/start", json=config_2)
```

Then compare in MLflow UI:
1. Select both runs (checkboxes)
2. Click "Compare"
3. See side-by-side metrics and parameters

## 📊 Common Use Cases

### Use Case 1: Production-Ready Full Training

```python
config = {
    "run_name": "production-model-v1",
    "dataset_name": "imdb",
    "use_lora": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "num_epochs": 3,
    "learning_rate": 2e-4,
    "batch_size": 4,
    # No max_samples = use full dataset
    "use_4bit": True,
    "use_flash_attention": True,
    "tags": {
        "environment": "production",
        "version": "1.0"
    }
}
```

### Use Case 2: Hyperparameter Sweep

```python
import requests

API_URL = "http://localhost:8000"

# Test different LoRA ranks
for rank in [8, 16, 32, 64]:
    config = {
        "run_name": f"rank-{rank}-test",
        "dataset_name": "imdb",
        "lora_r": rank,
        "lora_alpha": rank * 2,
        "num_epochs": 2,
        "max_samples": 1000,
        "tags": {"sweep": "lora_rank"}
    }
    requests.post(f"{API_URL}/training/start", json=config)

# View results in MLflow UI
```

### Use Case 3: Custom Dataset

```python
# 1. Prepare your CSV
# dataset.csv:
# text,label
# "Great product!",1
# "Terrible experience",0
# ...

# 2. Upload dataset
files = {"file": open("dataset.csv", "rb")}
requests.post(
    "http://localhost:8000/datasets/upload",
    files=files,
    params={"dataset_name": "my_product_reviews"}
)

# 3. Train on custom dataset
config = {
    "run_name": "custom-dataset-model",
    "dataset_name": "custom",
    "dataset_path": "./data/datasets/my_product_reviews_dataset.csv",
    "use_lora": True,
    "num_epochs": 3
}
requests.post("http://localhost:8000/training/start", json=config)
```

## 🎯 Training Options Explained

### Essential Parameters

| Parameter | Description | Recommended Values |
|-----------|-------------|-------------------|
| `use_lora` | Enable LoRA (vs full fine-tuning) | `true` (much faster) |
| `lora_r` | LoRA rank (model capacity) | 8-64 (16 is good default) |
| `lora_alpha` | LoRA scaling factor | 2× the rank |
| `num_epochs` | Training iterations | 2-5 |
| `learning_rate` | Learning rate | 1e-4 to 5e-4 |
| `batch_size` | Samples per batch | 2-8 (depends on GPU) |
| `max_samples` | Limit dataset size | null (full) or 100-1000 (testing) |

### Optimization Parameters

| Parameter | Description | When to Use |
|-----------|-------------|-------------|
| `use_4bit` | 4-bit quantization | Always (saves 75% memory) |
| `use_flash_attention` | Faster attention | If available (2-4× faster) |
| `gradient_checkpointing` | Trade compute for memory | Large models, small GPU |

## 🔍 Monitoring Your Training

### View Live Logs

```bash
# API logs
docker-compose logs -f api

# Training worker logs
docker-compose logs -f worker

# All logs
docker-compose logs -f
```

### Check GPU Usage

```bash
# Install monitoring
make gpu-monitor

# Or manually
watch -n 1 nvidia-smi
```

### API Endpoints for Monitoring

```python
# Get all training jobs
requests.get("http://localhost:8000/training/jobs")

# Get specific job status
requests.get(f"http://localhost:8000/training/jobs/{job_id}")

# List all experiments
requests.get("http://localhost:8000/experiments/runs")

# Get best model
requests.get("http://localhost:8000/experiments/best-run?metric=eval_loss")
```

## 🚢 Deploy Your Model

Once training is complete:

```bash
# 1. Find your model in MLflow UI (http://localhost:5000)
# 2. Note the model URI (e.g., models:/gpt2-lora-sentiment/1)

# 3. Deploy for inference
python src/deployment/deploy.py \
  models:/gpt2-lora-sentiment/1 \
  gpt2-medium \
  8001

# 4. Test inference
curl -X POST http://localhost:8001/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This movie was absolutely",
    "max_length": 50,
    "temperature": 0.7
  }'

# 5. Sentiment prediction (IMDB model)
curl -X POST http://localhost:8001/predict-sentiment \
  -d "text=This movie was fantastic!"
```

## 🛠️ Useful Commands

```bash
# Start services
make start

# Stop services
make stop

# View logs
make logs

# Check status
make status

# Access API container
make shell-api

# Run tests
make test

# Clean everything (⚠️ deletes data)
make clean

# Create backup
make backup
```

## ❓ Troubleshooting

### Issue: Out of Memory

**Solution 1**: Reduce batch size
```python
config["batch_size"] = 2
config["gradient_accumulation_steps"] = 8
```

**Solution 2**: Enable 4-bit quantization
```python
config["use_4bit"] = True
```

**Solution 3**: Use smaller model
```python
config["model_name"] = "gpt2"  # Instead of gpt2-medium
```

### Issue: Training Too Slow

**Solution 1**: Use smaller dataset for testing
```python
config["max_samples"] = 500
```

**Solution 2**: Enable optimizations
```python
config["use_flash_attention"] = True
config["gradient_checkpointing"] = False  # Faster but more memory
```

### Issue: Services Not Starting

```bash
# Check logs
docker-compose logs

# Restart services
docker-compose restart

# Rebuild if needed
docker-compose build --no-cache
docker-compose up -d
```

### Issue: MLflow UI Not Accessible

```bash
# Check MLflow health
curl http://localhost:5000/health

# Restart MLflow
docker-compose restart mlflow

# Check firewall
sudo ufw allow 5000
```


## 🎓 Learning Resources

- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [MLflow Guide](https://mlflow.org/docs/latest/index.html)
- [Training Tips](./docs/training_tips.md) (if available)

## 💬 Getting Help

- Check logs: `make logs`
- Review docs: `README.md`, `ARCHITECTURE.md`
- Run tests: `make test`
- Open issue on GitHub

---
