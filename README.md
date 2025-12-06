# LoRA/SFT Pipeline Manager with MLflow

A complete, production-ready MLOps platform for managing LoRA and full fine-tuning experiments with comprehensive tracking, versioning, and deployment capabilities.

## 🎯 Features

### Core Capabilities
- **Dataset Management**: Upload, validate, and preprocess datasets
- **LoRA Fine-tuning**: Parameter-efficient fine-tuning with PEFT
- **Full SFT**: Traditional full fine-tuning support
- **MLflow Integration**: Complete experiment tracking and model registry
- **GPU Optimization**: 4-bit quantization, Flash Attention 2, gradient checkpointing
- **Model Deployment**: RESTful API for model inference
- **Auto Model Registry**: Automatic model versioning and stage transitions

### MLflow Tracking
- **Metrics**: Training loss, validation loss, accuracy, perplexity
- **Hyperparameters**: Learning rate, epochs, batch size, LoRA rank/alpha
- **Artifacts**: Model checkpoints, LoRA adapters, tokenizers, training plots
- **Comparison**: Side-by-side run comparisons
- **Best Model Selection**: Automatic best model identification

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Client Layer                          │
│               (API Clients / Web UI)                     │
└─────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              FastAPI Backend (Port 8000)                 │
│  • Dataset Upload    • Training Scheduler                │
│  • Experiment Manager • Model Registry API               │
└─────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│           MLflow Tracking Server (Port 5000)             │
│  • PostgreSQL Backend  • MinIO Artifact Store            │
│  • Experiment Tracking • Model Registry                  │
└─────────────────────────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              Training Workers (GPU)                      │
│  • HuggingFace Transformers  • PEFT (LoRA)              │
│  • 4-bit Quantization        • Flash Attention           │
└─────────────────────────────────────────────────────────┘
```

## 📋 Prerequisites

- Docker and Docker Compose
- NVIDIA GPU with CUDA support (optional but recommended)
- 16GB+ RAM
- 50GB+ free disk space

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Clone the repository
git clone <repository-url>
cd lora-sft-pipeline

# Make setup script executable
chmod +x setup.sh

# Run setup
./setup.sh
```

### 2. Verify Installation

```bash
# Check all services are running
docker-compose ps

# Expected output: All services should be "Up" and "healthy"
```

### 3. Access the Services

- **MLflow UI**: http://localhost:5000
- **API Documentation**: http://localhost:8000/docs
- **MinIO Console**: http://localhost:9001 (credentials: minioadmin/minioadmin)

### 4. Run Your First Training

```python
# examples/run_training.py
import requests

config = {
    "run_name": "my-first-lora",
    "dataset_name": "imdb",
    "use_lora": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "num_epochs": 3,
    "learning_rate": 2e-4,
    "batch_size": 4,
    "max_samples": 1000,  # Quick test
    "use_4bit": True,
    "use_flash_attention": True
}

response = requests.post("http://localhost:8000/training/start", json=config)
print(response.json())
```

## 📊 Dataset Support

### Pre-configured Datasets
- **IMDB**: Movie reviews sentiment analysis (default)
- **AG News**: News article classification
- **Yelp Reviews**: Restaurant review sentiment
- **Emotion**: Emotion classification

### Custom Datasets

Upload your own dataset via API:

```python
import requests

files = {"file": open("my_dataset.csv", "rb")}
response = requests.post(
    "http://localhost:8000/datasets/upload",
    files=files,
    params={"dataset_name": "my_custom_dataset"}
)
```

Dataset format (CSV):
```csv
text,label
"This is great!",1
"Not good at all",0
```

## 🎛️ Configuration

Edit `config.yaml` to customize:

```yaml
# Model Configuration
model:
  name: "gpt2-medium"  # Base model
  use_flash_attention: true
  load_in_4bit: true

# LoRA Configuration
lora:
  enabled: true
  r: 16  # Rank
  lora_alpha: 32
  lora_dropout: 0.05

# Training Configuration
training:
  num_train_epochs: 3
  learning_rate: 2.0e-4
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
```

## 🔧 API Endpoints

### Dataset Management

```bash
# List datasets
curl http://localhost:8000/datasets/list

# Upload dataset
curl -X POST -F "file=@dataset.csv" \
  http://localhost:8000/datasets/upload?dataset_name=custom

# Get dataset info
curl http://localhost:8000/datasets/imdb/info
```

### Training

```bash
# Start training
curl -X POST http://localhost:8000/training/start \
  -H "Content-Type: application/json" \
  -d '{
    "run_name": "test-run",
    "dataset_name": "imdb",
    "use_lora": true,
    "num_epochs": 3
  }'

# List jobs
curl http://localhost:8000/training/jobs

# Get job status
curl http://localhost:8000/training/jobs/{job_id}
```

### Experiments

```bash
# List runs
curl http://localhost:8000/experiments/runs

# Get specific run
curl http://localhost:8000/experiments/runs/{run_id}

# Get best run
curl http://localhost:8000/experiments/best-run?metric=eval_loss

# Compare runs
curl -X POST http://localhost:8000/experiments/compare \
  -H "Content-Type: application/json" \
  -d '["run_id_1", "run_id_2"]'
```

### Model Registry

```bash
# List registered models
curl http://localhost:8000/models/list

# Transition model stage
curl -X POST http://localhost:8000/models/{model_name}/transition \
  -H "Content-Type: application/json" \
  -d '{
    "version": "1",
    "stage": "Production"
  }'
```

## 🚢 Model Deployment

Deploy a trained model for inference:

```bash
# Deploy model
python src/deployment/deploy.py \
  models:/gpt2-lora-sentiment/1 \
  gpt2-medium \
  8001

# Test inference
curl -X POST http://localhost:8001/generate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This movie was absolutely",
    "max_length": 50,
    "temperature": 0.7
  }'

# Sentiment prediction
curl -X POST http://localhost:8001/predict-sentiment \
  -H "Content-Type: application/json" \
  -d '{"text": "I loved this movie! It was fantastic."}'
```

## 📈 MLflow Experiment Tracking

### View Experiments

1. Open http://localhost:5000
2. Navigate to your experiment
3. Compare runs, view metrics, and download artifacts

### Tracked Metrics

- **Training Metrics**: loss, learning_rate, epoch
- **Evaluation Metrics**: eval_loss, perplexity, accuracy
- **System Metrics**: training_time, samples_per_second
- **Custom Metrics**: Add your own via MLflow API

### Tracked Artifacts

- LoRA adapter weights
- Full model checkpoints
- Tokenizer files
- Training plots (loss, perplexity)
- Configuration files
- Training logs

## 🔍 Monitoring and Debugging

### View Logs

```bash
# All services
docker-compose logs -f

# Specific service
docker-compose logs -f api
docker-compose logs -f worker
docker-compose logs -f mlflow
```

### Access Container

```bash
# API container
docker-compose exec api bash

# Worker container
docker-compose exec worker bash
```

### GPU Monitoring

```bash
# Monitor GPU usage
watch -n 1 nvidia-smi
```

## 🎨 Training Examples

### Example 1: Quick Test (1000 samples)

```python
{
    "run_name": "quick-test",
    "dataset_name": "imdb",
    "max_samples": 1000,
    "num_epochs": 1,
    "use_lora": True,
    "lora_r": 8,
    "use_4bit": True
}
```

### Example 2: Full Training

```python
{
    "run_name": "full-imdb-lora",
    "dataset_name": "imdb",
    "num_epochs": 3,
    "use_lora": True,
    "lora_r": 16,
    "lora_alpha": 32,
    "learning_rate": 2e-4,
    "batch_size": 4,
    "use_4bit": True,
    "use_flash_attention": True
}
```

### Example 3: High-Rank LoRA

```python
{
    "run_name": "high-rank-lora",
    "dataset_name": "imdb",
    "num_epochs": 3,
    "use_lora": True,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_dropout": 0.1,
    "learning_rate": 1e-4,
    "use_4bit": True
}
```

### Example 4: Full Fine-tuning

```python
{
    "run_name": "full-finetuning",
    "dataset_name": "imdb",
    "use_lora": False,
    "num_epochs": 2,
    "learning_rate": 5e-5,
    "batch_size": 2,
    "gradient_checkpointing": True
}
```

## 🧪 Testing Different Configurations

Run hyperparameter sweeps:

```python
import requests

# Test different LoRA ranks
for rank in [8, 16, 32, 64]:
    config = {
        "run_name": f"lora-rank-{rank}",
        "dataset_name": "imdb",
        "use_lora": True,
        "lora_r": rank,
        "lora_alpha": rank * 2,
        "num_epochs": 3,
        "max_samples": 5000
    }
    requests.post("http://localhost:8000/training/start", json=config)

# Compare results in MLflow UI
```

## 📦 Project Structure

```
lora-sft-pipeline/
├── config.yaml              # Main configuration
├── docker-compose.yml       # Docker services
├── requirements.txt         # Python dependencies
├── setup.sh                 # Setup script
├── README.md               # This file
│
├── src/
│   ├── mlflow_tracker.py   # MLflow tracking module
│   ├── data/
│   │   └── data_manager.py # Dataset management
│   ├── training/
│   │   ├── trainer.py      # LoRA/SFT trainer
│   │   └── worker.py       # Training worker
│   ├── deployment/
│   │   └── deploy.py       # Model deployment
│   └── api/
│       └── main.py         # FastAPI application
│
├── examples/
│   └── run_training.py     # Example training script
│
├── Dockerfile.mlflow       # MLflow server image
├── Dockerfile.api          # API server image
└── Dockerfile.worker       # Training worker image
```

## 🔐 Security Considerations

### Production Deployment

1. **Change default credentials**:
   ```yaml
   # PostgreSQL
   POSTGRES_PASSWORD: <strong-password>
   
   # MinIO
   MINIO_ROOT_USER: <secure-username>
   MINIO_ROOT_PASSWORD: <secure-password>
   ```

2. **Use HTTPS**: Configure reverse proxy (nginx) with SSL

3. **Authentication**: Add API authentication (JWT tokens)

4. **Network isolation**: Use Docker networks to isolate services

5. **Secrets management**: Use Docker secrets or environment variables

## 🐛 Troubleshooting

### Common Issues

**Issue**: Services not starting
```bash
# Check logs
docker-compose logs

# Restart services
docker-compose restart
```

**Issue**: Out of GPU memory
```yaml
# Reduce batch size in config.yaml
training:
  per_device_train_batch_size: 2  # Reduce from 4
  gradient_accumulation_steps: 8  # Increase to compensate
```

**Issue**: MLflow can't connect to MinIO
```bash
# Check MinIO is running
docker-compose ps minio

# Recreate bucket
docker-compose exec minio mc mb myminio/mlflow-artifacts --ignore-existing
```

**Issue**: Training very slow on CPU
- Use GPU or reduce dataset size with `max_samples`
- Consider using smaller model like `gpt2` instead of `gpt2-medium`

## 📚 Additional Resources

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [HuggingFace PEFT](https://huggingface.co/docs/peft)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📄 License

This project is licensed under the MIT License.

## 🙏 Acknowledgments

- HuggingFace for Transformers and PEFT
- MLflow team for the excellent tracking platform
- FastAPI for the web framework
- The open-source community

---

**Happy Fine-tuning! 🚀**

For questions or issues, please open a GitHub issue or contact the maintainers.