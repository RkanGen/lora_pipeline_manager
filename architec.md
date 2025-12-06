# LoRA/SFT Pipeline Architecture

## System Overview

The LoRA/SFT Pipeline Manager is a comprehensive MLOps platform designed for efficient fine-tuning of large language models using LoRA (Low-Rank Adaptation) or full supervised fine-tuning (SFT).

## Architecture Components

### 1. Client Layer

**Purpose**: Interface for users to interact with the system

**Components**:
- REST API clients (curl, Python requests, etc.)
- Web UI (optional, can be added)
- CLI tools

**Responsibilities**:
- Submit training jobs
- Query experiment results
- Manage datasets
- Deploy models

### 2. API Layer (FastAPI)

**Purpose**: Centralized backend service for all operations

**Port**: 8000

**Key Modules**:

#### Dataset Management (`/datasets/*`)
- Upload custom datasets
- List available datasets
- Validate dataset formats
- Get dataset statistics

#### Training Orchestration (`/training/*`)
- Start training jobs
- Monitor job status
- Queue management
- Resource allocation

#### Experiment Tracking (`/experiments/*`)
- List all runs
- Compare multiple runs
- Get best performing run
- Access run artifacts

#### Model Registry (`/models/*`)
- List registered models
- Version management
- Stage transitions (Staging → Production)

**Technologies**:
- FastAPI for REST API
- Pydantic for data validation
- Background tasks for async training
- Docker containerization

### 3. MLflow Tracking Server

**Purpose**: Experiment tracking and model registry

**Port**: 5000

**Components**:

#### Backend Store (PostgreSQL)
- Stores experiment metadata
- Run information
- Parameters and metrics
- Tags and notes

**Schema**:
```
experiments
├── experiment_id
├── name
├── artifact_location
└── lifecycle_stage

runs
├── run_id
├── experiment_id
├── start_time
├── end_time
├── status
└── artifact_uri

metrics
├── key
├── value
├── timestamp
└── step

params
├── key
└── value
```

#### Artifact Store (MinIO)
- Model checkpoints
- LoRA adapters
- Training plots
- Configuration files
- Logs

**Storage Structure**:
```
mlflow-artifacts/
└── {experiment_id}/
    └── {run_id}/
        ├── artifacts/
        │   ├── model/
        │   ├── lora_adapter/
        │   ├── plots/
        │   └── configs/
        └── metrics/
```

#### Model Registry
- Model versioning
- Stage management
- Model lineage tracking
- Metadata storage

### 4. Training Workers

**Purpose**: Execute training jobs on GPU

**Technologies**:
- HuggingFace Transformers
- PEFT (Parameter-Efficient Fine-Tuning)
- PyTorch
- BitsAndBytes for quantization

**Optimizations**:

#### 4-bit Quantization
```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)
```
- Reduces memory by 75%
- Enables fine-tuning of larger models
- Minimal performance loss

#### Flash Attention 2
- 2-4x faster attention computation
- Reduced memory usage
- Better scaling to long sequences

#### Gradient Checkpointing
- Trades computation for memory
- Enables larger batch sizes
- Essential for limited GPU memory

#### LoRA Configuration
```python
LoraConfig(
    r=16,              # Rank of decomposition
    lora_alpha=32,     # Scaling factor
    target_modules=[   # Which layers to adapt
        "c_attn",
        "c_proj"
    ],
    lora_dropout=0.05
)
```

### 5. Data Management Layer

**Purpose**: Handle dataset loading, preprocessing, and validation

**Key Functions**:

#### Dataset Loading
- HuggingFace datasets integration
- Custom CSV/JSON support
- Automatic train/val/test splits

#### Preprocessing
```python
# Causal LM format
"Review: {text}\nSentiment: {label}"

# Tokenization
tokenizer(
    texts,
    truncation=True,
    padding="max_length",
    max_length=512
)
```

#### Validation
- Schema checking
- Null value detection
- Distribution analysis
- Format verification

## Data Flow

### Training Pipeline

```
1. User Request
   └─→ POST /training/start
       ├─ Validate config
       ├─ Generate job_id
       └─ Queue training task

2. Background Task
   ├─→ Start MLflow run
   ├─→ Load dataset
   │   ├─ Download from HuggingFace
   │   ├─ Preprocess & tokenize
   │   └─ Create DataLoaders
   ├─→ Load model
   │   ├─ Apply quantization
   │   ├─ Setup LoRA adapters
   │   └─ Enable optimizations
   ├─→ Training loop
   │   ├─ Forward pass
   │   ├─ Backward pass
   │   ├─ Log metrics to MLflow
   │   └─ Save checkpoints
   ├─→ Evaluation
   │   ├─ Test set metrics
   │   └─ Generate plots
   ├─→ Save artifacts
   │   ├─ Model/LoRA weights
   │   ├─ Tokenizer
   │   └─ Training plots
   └─→ Register model
       └─ MLflow Model Registry

3. MLflow Tracking
   ├─→ Store metadata (PostgreSQL)
   └─→ Store artifacts (MinIO)
```

### Inference Pipeline

```
1. Load Model
   ├─→ Fetch from Model Registry
   ├─→ Download artifacts
   └─→ Initialize model

2. Serve API
   ├─→ POST /generate
   │   ├─ Tokenize input
   │   ├─ Generate text
   │   └─ Return output
   └─→ POST /predict-sentiment
       ├─ Format prompt
       ├─ Generate prediction
       └─ Parse result
```

## Storage Architecture

### Local Development
```
project/
├── data/
│   └── datasets/          # Custom datasets
├── outputs/
│   └── {job_id}/          # Training outputs
│       ├── model/
│       ├── plots/
│       └── checkpoints/
├── mlruns/                # MLflow local storage
└── logs/                  # Application logs
```

### Production (S3/MinIO)
```
s3://mlflow-artifacts/
├── {experiment_id}/
│   └── {run_id}/
│       ├── artifacts/
│       │   ├── model/
│       │   │   ├── adapter_config.json
│       │   │   ├── adapter_model.bin
│       │   │   └── README.md
│       │   ├── plots/
│       │   │   ├── training_loss.png
│       │   │   └── perplexity.png
│       │   └── configs/
│       │       └── training_config.yaml
│       └── metrics/
│           ├── train_loss.csv
│           └── eval_loss.csv
```

## Scalability Considerations

### Horizontal Scaling

**API Layer**:
- Load balancer (nginx/HAProxy)
- Multiple API instances
- Session management

**Training Workers**:
- Multiple GPU nodes
- Job queue (Redis/RabbitMQ)
- Distributed training

**MLflow**:
- Separate tracking and registry servers
- Read replicas for PostgreSQL
- CDN for artifact serving

### Vertical Scaling

**GPU Memory**:
- Larger batch sizes
- Bigger models
- Longer sequences

**CPU/RAM**:
- More preprocessing workers
- Larger datasets in memory
- Faster data loading

## Security Architecture

### Authentication & Authorization

```python
# API Authentication
@app.middleware("http")
async def authenticate(request: Request, call_next):
    token = request.headers.get("Authorization")
    # Verify JWT token
    user = verify_token(token)
    request.state.user = user
    return await call_next(request)
```

### Network Security

```
Internet
    ↓
[Load Balancer + SSL]
    ↓
[API Gateway]
    ↓
┌─────────────────────────────────┐
│   Docker Network (Isolated)     │
│                                 │
│  [API] ←→ [MLflow] ←→ [Workers] │
│    ↓         ↓           ↓      │
│  [PostgreSQL]  [MinIO]          │
└─────────────────────────────────┘
```

### Data Security

- Encryption at rest (MinIO)
- Encryption in transit (HTTPS)
- Secure credential storage (secrets)
- Access control lists (ACLs)

## Monitoring & Observability

### Metrics to Track

**System Metrics**:
- API response times
- GPU utilization
- Memory usage
- Disk I/O

**ML Metrics**:
- Training loss
- Validation loss
- Perplexity
- Convergence rate

**Business Metrics**:
- Training jobs per day
- Success rate
- Average training time
- Cost per model

### Logging Strategy

```python
# Structured logging
logger.info(
    "Training started",
    extra={
        "job_id": job_id,
        "dataset": dataset_name,
        "model": model_name,
        "lora_rank": lora_r
    }
)
```

### Alerting

- Failed training jobs
- High error rates
- Resource exhaustion
- Anomalous metrics

## Disaster Recovery

### Backup Strategy

**Database** (PostgreSQL):
- Daily automated backups
- Point-in-time recovery
- Cross-region replication

**Artifacts** (MinIO):
- Versioned objects
- Cross-region replication
- Lifecycle policies

**Code**:
- Git repository
- Tagged releases
- Configuration as code

### Recovery Procedures

1. **Database Failure**:
   - Failover to replica
   - Restore from backup
   - Verify data integrity

2. **Artifact Store Failure**:
   - Switch to replica
   - Re-upload from backups
   - Update artifact URIs

3. **Complete System Failure**:
   - Restore from backups
   - Redeploy infrastructure
   - Verify all services

## Performance Optimization

### Training Speed

**Techniques**:
- Mixed precision (FP16/BF16)
- Gradient accumulation
- DataLoader optimization
- Parallel data loading

**Benchmarks** (GPT-2 Medium on IMDB):
- Full fine-tuning: ~30min/epoch (RTX 3090)
- LoRA (r=16): ~15min/epoch (RTX 3090)
- 4-bit + LoRA: ~10min/epoch (RTX 3090)

### API Response Time

**Targets**:
- GET requests: <100ms
- POST /training/start: <500ms
- Model inference: <2s

**Optimizations**:
- Response caching
- Database indexing
- Async processing
- Connection pooling

## Future Enhancements

### Planned Features

1. **Web UI Dashboard**
   - Visual experiment comparison
   - Real-time training monitoring
   - Interactive hyperparameter tuning

2. **Advanced Scheduling**
   - Priority queues
   - Resource quotas
   - Preemption policies

3. **Distributed Training**
   - Multi-GPU support
   - Multi-node training
   - Parameter server architecture

4. **AutoML Integration**
   - Hyperparameter optimization (Optuna)
   - Neural architecture search
   - Automated model selection

5. **Enhanced Monitoring**
   - Prometheus metrics
   - Grafana dashboards
   - Cost tracking

### Integration Roadmap

- Kubernetes deployment
- CI/CD pipelines
- Model serving (TorchServe)
- A/B testing framework
- Feature store integration