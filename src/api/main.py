"""
FastAPI Backend for LoRA/SFT Pipeline Manager
Main API endpoints for dataset management, training, and experiment tracking
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import yaml
import os
from pathlib import Path
import logging
import uuid
from datetime import datetime

from ..mlflow_tracker import MLflowTracker
from ..data.data_manager import DataManager
from ..training.trainer import LoRATrainer
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="LoRA/SFT Pipeline Manager",
    description="MLOps platform for managing LoRA and full fine-tuning experiments",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load configuration
CONFIG_PATH = os.getenv("CONFIG_PATH", "./config.yaml")
with open(CONFIG_PATH) as f:
    config = yaml.safe_load(f)

# Initialize MLflow tracker
mlflow_tracker = MLflowTracker(
    tracking_uri=config["mlflow"]["tracking_uri"],
    experiment_name=config["mlflow"]["experiment_name"]
)

# Track active training jobs
active_jobs: Dict[str, Dict[str, Any]] = {}


# Pydantic models
class TrainingRequest(BaseModel):
    """Training job request"""
    run_name: Optional[str] = Field(None, description="Name for the training run")
    dataset_name: str = Field("imdb", description="Dataset name (imdb, custom)")
    dataset_path: Optional[str] = Field(None, description="Path to custom dataset")
    
    # Model config overrides
    model_name: Optional[str] = Field(None, description="Model name override")
    use_lora: bool = Field(True, description="Use LoRA or full fine-tuning")
    
    # LoRA hyperparameters
    lora_r: Optional[int] = Field(None, description="LoRA rank")
    lora_alpha: Optional[int] = Field(None, description="LoRA alpha")
    lora_dropout: Optional[float] = Field(None, description="LoRA dropout")
    
    # Training hyperparameters
    num_epochs: Optional[int] = Field(None, description="Number of training epochs")
    learning_rate: Optional[float] = Field(None, description="Learning rate")
    batch_size: Optional[int] = Field(None, description="Training batch size")
    max_samples: Optional[int] = Field(None, description="Max samples for quick test")
    
    # Optimization
    use_4bit: Optional[bool] = Field(None, description="Use 4-bit quantization")
    use_flash_attention: Optional[bool] = Field(None, description="Use Flash Attention 2")
    gradient_checkpointing: Optional[bool] = Field(None, description="Use gradient checkpointing")
    
    tags: Optional[Dict[str, str]] = Field(None, description="Custom tags for the run")


class DatasetInfo(BaseModel):
    """Dataset information response"""
    name: str
    num_train: int
    num_validation: int
    num_test: int
    features: List[str]
    statistics: Optional[Dict[str, Any]] = None


class RunInfo(BaseModel):
    """MLflow run information"""
    run_id: str
    run_name: Optional[str]
    status: str
    start_time: Optional[str]
    end_time: Optional[str]
    metrics: Dict[str, float]
    params: Dict[str, Any]
    tags: Dict[str, str]


class ModelInfo(BaseModel):
    """Model registry information"""
    name: str
    version: str
    stage: str
    description: Optional[str]
    run_id: str


# API Endpoints

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "LoRA/SFT Pipeline Manager API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "mlflow_uri": config["mlflow"]["tracking_uri"],
        "timestamp": datetime.now().isoformat()
    }


@app.post("/datasets/upload")
async def upload_dataset(
    file: UploadFile = File(...),
    dataset_name: str = "custom"
):
    """
    Upload a custom dataset
    
    Args:
        file: Dataset file (CSV or JSON)
        dataset_name: Name for the dataset
        
    Returns:
        Upload confirmation
    """
    try:
        # Create datasets directory
        datasets_dir = Path("./data/datasets")
        datasets_dir.mkdir(parents=True, exist_ok=True)
        
        # Save file
        file_path = datasets_dir / f"{dataset_name}_{file.filename}"
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        logger.info(f"Dataset uploaded: {file_path}")
        
        return {
            "message": "Dataset uploaded successfully",
            "dataset_name": dataset_name,
            "file_path": str(file_path),
            "file_size": len(content)
        }
    
    except Exception as e:
        logger.error(f"Dataset upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/datasets/list")
async def list_datasets():
    """
    List available datasets
    
    Returns:
        List of available datasets
    """
    try:
        datasets = [
            {
                "name": "imdb",
                "type": "huggingface",
                "description": "IMDB movie reviews for sentiment analysis"
            },
            {
                "name": "ag_news",
                "type": "huggingface",
                "description": "AG News topic classification"
            },
            {
                "name": "yelp_review_full",
                "type": "huggingface",
                "description": "Yelp restaurant reviews"
            }
        ]
        
        # Add custom datasets
        datasets_dir = Path("./data/datasets")
        if datasets_dir.exists():
            for file_path in datasets_dir.glob("*"):
                if file_path.suffix in [".csv", ".json"]:
                    datasets.append({
                        "name": file_path.stem,
                        "type": "custom",
                        "path": str(file_path),
                        "size": file_path.stat().st_size
                    })
        
        return {"datasets": datasets}
    
    except Exception as e:
        logger.error(f"Failed to list datasets: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/datasets/{dataset_name}/info")
async def get_dataset_info(dataset_name: str):
    """
    Get information about a specific dataset
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Dataset information
    """
    try:
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model"]["tokenizer_name"])
        
        # Initialize data manager
        data_manager = DataManager(
            tokenizer=tokenizer,
            max_length=config["model"]["max_length"]
        )
        
        # Load dataset
        if dataset_name == "imdb":
            data_manager.load_imdb_dataset()
        else:
            raise HTTPException(status_code=404, detail=f"Dataset {dataset_name} not found")
        
        # Get statistics
        stats = data_manager.get_dataset_statistics()
        
        return DatasetInfo(
            name=dataset_name,
            num_train=stats["num_train"],
            num_validation=stats["num_validation"],
            num_test=stats["num_test"],
            features=stats["features"],
            statistics=stats
        )
    
    except Exception as e:
        logger.error(f"Failed to get dataset info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def run_training_job(job_id: str, request: TrainingRequest):
    """
    Background task to run training
    
    Args:
        job_id: Unique job ID
        request: Training request parameters
    """
    try:
        # Update job status
        active_jobs[job_id]["status"] = "running"
        active_jobs[job_id]["start_time"] = datetime.now().isoformat()
        
        # Create modified config
        job_config = config.copy()
        
        # Apply overrides
        if request.model_name:
            job_config["model"]["name"] = request.model_name
        if request.lora_r:
            job_config["lora"]["r"] = request.lora_r
        if request.lora_alpha:
            job_config["lora"]["lora_alpha"] = request.lora_alpha
        if request.lora_dropout:
            job_config["lora"]["lora_dropout"] = request.lora_dropout
        if request.num_epochs:
            job_config["training"]["num_train_epochs"] = request.num_epochs
        if request.learning_rate:
            job_config["training"]["learning_rate"] = request.learning_rate
        if request.batch_size:
            job_config["training"]["per_device_train_batch_size"] = request.batch_size
        if request.use_4bit is not None:
            job_config["model"]["load_in_4bit"] = request.use_4bit
        if request.use_flash_attention is not None:
            job_config["model"]["use_flash_attention"] = request.use_flash_attention
        if request.gradient_checkpointing is not None:
            job_config["training"]["gradient_checkpointing"] = request.gradient_checkpointing
        
        job_config["lora"]["enabled"] = request.use_lora
        
        # Start MLflow run
        run_name = request.run_name or f"training_{job_id[:8]}"
        tags = request.tags or {}
        tags.update({
            "job_id": job_id,
            "dataset": request.dataset_name,
            "lora_enabled": str(request.use_lora)
        })
        
        mlflow_tracker.start_run(run_name=run_name, tags=tags)
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(job_config["model"]["tokenizer_name"])
        
        # Initialize data manager
        data_manager = DataManager(
            tokenizer=tokenizer,
            max_length=job_config["model"]["max_length"]
        )
        
        # Load and prepare dataset
        logger.info(f"Loading dataset: {request.dataset_name}")
        if request.dataset_name == "imdb":
            data_manager.load_imdb_dataset(max_samples=request.max_samples)
        else:
            data_manager.load_custom_dataset(request.dataset_path)
        
        # Log dataset info
        mlflow_tracker.log_dataset_info(data_manager.get_dataset_statistics())
        
        # Tokenize dataset
        tokenized_dataset = data_manager.tokenize_dataset(
            preprocessing_type="causal_lm"
        )
        
        # Initialize trainer
        logger.info("Initializing trainer...")
        trainer = LoRATrainer(
            config=job_config,
            mlflow_tracker=mlflow_tracker,
            data_manager=data_manager
        )
        
        # Load model and setup LoRA
        trainer.load_model_and_tokenizer()
        trainer.setup_lora()
        
        # Train
        logger.info("Starting training...")
        train_result = trainer.train(tokenized_dataset)
        
        # Evaluate
        eval_results = trainer.evaluate(tokenized_dataset)
        
        # Save model
        output_dir = f"./outputs/{job_id}"
        trainer.save_model(output_dir)
        
        # Create plots
        trainer.create_training_plots(f"{output_dir}/plots")
        
        # Register model in MLflow
        if job_config["lora"]["enabled"]:
            model_uri = f"runs:/{mlflow_tracker.run_id}/model"
            mlflow_tracker.register_model(
                model_uri=model_uri,
                model_name=job_config["mlflow"]["registered_model_name"],
                tags=tags,
                description=f"LoRA fine-tuned model - {run_name}"
            )
        
        # End MLflow run
        mlflow_tracker.end_run(status="FINISHED")
        
        # Update job status
        active_jobs[job_id]["status"] = "completed"
        active_jobs[job_id]["end_time"] = datetime.now().isoformat()
        active_jobs[job_id]["run_id"] = mlflow_tracker.run_id
        active_jobs[job_id]["metrics"] = eval_results
        
        logger.info(f"Training job {job_id} completed successfully")
    
    except Exception as e:
        logger.error(f"Training job {job_id} failed: {e}")
        active_jobs[job_id]["status"] = "failed"
        active_jobs[job_id]["error"] = str(e)
        active_jobs[job_id]["end_time"] = datetime.now().isoformat()
        
        # End MLflow run with failure status
        if mlflow_tracker.current_run:
            mlflow_tracker.end_run(status="FAILED")


@app.post("/training/start")
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks
):
    """
    Start a training job
    
    Args:
        request: Training configuration
        background_tasks: FastAPI background tasks
        
    Returns:
        Job information
    """
    try:
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Initialize job tracking
        active_jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "request": request.dict(),
            "created_at": datetime.now().isoformat()
        }
        
        # Add training to background tasks
        background_tasks.add_task(run_training_job, job_id, request)
        
        logger.info(f"Training job {job_id} queued")
        
        return {
            "message": "Training job started",
            "job_id": job_id,
            "status": "queued"
        }
    
    except Exception as e:
        logger.error(f"Failed to start training: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/training/jobs")
async def list_training_jobs():
    """
    List all training jobs
    
    Returns:
        List of training jobs
    """
    return {"jobs": list(active_jobs.values())}


@app.get("/training/jobs/{job_id}")
async def get_training_job(job_id: str):
    """
    Get status of a specific training job
    
    Args:
        job_id: Job ID
        
    Returns:
        Job information
    """
    if job_id not in active_jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return active_jobs[job_id]


@app.get("/experiments/runs")
async def list_runs(
    limit: int = 50,
    order_by: str = "start_time DESC"
):
    """
    List MLflow runs
    
    Args:
        limit: Maximum number of runs to return
        order_by: Order by clause
        
    Returns:
        List of runs
    """
    try:
        runs = mlflow_tracker.client.search_runs(
            experiment_ids=[mlflow_tracker.experiment_id],
            order_by=[order_by],
            max_results=limit
        )
        
        run_list = []
        for run in runs:
            run_list.append(RunInfo(
                run_id=run.info.run_id,
                run_name=run.data.tags.get("mlflow.runName"),
                status=run.info.status,
                start_time=datetime.fromtimestamp(run.info.start_time / 1000).isoformat() if run.info.start_time else None,
                end_time=datetime.fromtimestamp(run.info.end_time / 1000).isoformat() if run.info.end_time else None,
                metrics=run.data.metrics,
                params=run.data.params,
                tags=run.data.tags
            ))
        
        return {"runs": [r.dict() for r in run_list]}
    
    except Exception as e:
        logger.error(f"Failed to list runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/experiments/runs/{run_id}")
async def get_run(run_id: str):
    """
    Get detailed information about a specific run
    
    Args:
        run_id: MLflow run ID
        
    Returns:
        Run details
    """
    try:
        run = mlflow_tracker.client.get_run(run_id)
        
        return RunInfo(
            run_id=run.info.run_id,
            run_name=run.data.tags.get("mlflow.runName"),
            status=run.info.status,
            start_time=datetime.fromtimestamp(run.info.start_time / 1000).isoformat() if run.info.start_time else None,
            end_time=datetime.fromtimestamp(run.info.end_time / 1000).isoformat() if run.info.end_time else None,
            metrics=run.data.metrics,
            params=run.data.params,
            tags=run.data.tags
        )
    
    except Exception as e:
        logger.error(f"Failed to get run: {e}")
        raise HTTPException(status_code=404, detail="Run not found")


@app.get("/experiments/best-run")
async def get_best_run(
    metric: str = "eval_loss",
    order: str = "ASC"
):
    """
    Get the best run based on a metric
    
    Args:
        metric: Metric to optimize
        order: Sort order (ASC or DESC)
        
    Returns:
        Best run information
    """
    try:
        best_run = mlflow_tracker.get_best_run(metric=metric, order_by=order)
        
        if not best_run:
            raise HTTPException(status_code=404, detail="No runs found")
        
        return best_run
    
    except Exception as e:
        logger.error(f"Failed to get best run: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/experiments/compare")
async def compare_runs(run_ids: List[str]):
    """
    Compare multiple runs
    
    Args:
        run_ids: List of run IDs to compare
        
    Returns:
        Comparison data
    """
    try:
        comparison = mlflow_tracker.compare_runs(run_ids)
        return {"comparison": comparison}
    
    except Exception as e:
        logger.error(f"Failed to compare runs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models/list")
async def list_models():
    """
    List registered models
    
    Returns:
        List of registered models
    """
    try:
        models = mlflow_tracker.client.search_registered_models()
        
        model_list = []
        for model in models:
            latest_versions = model.latest_versions
            for version in latest_versions:
                model_list.append(ModelInfo(
                    name=model.name,
                    version=version.version,
                    stage=version.current_stage,
                    description=version.description,
                    run_id=version.run_id
                ))
        
        return {"models": [m.dict() for m in model_list]}
    
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/models/{model_name}/transition")
async def transition_model_stage(
    model_name: str,
    version: str,
    stage: str
):
    """
    Transition model to a different stage
    
    Args:
        model_name: Name of the model
        version: Version number
        stage: Target stage (Staging, Production, Archived)
        
    Returns:
        Confirmation
    """
    try:
        mlflow_tracker.transition_model_stage(model_name, version, stage)
        
        return {
            "message": f"Model {model_name} version {version} transitioned to {stage}",
            "model_name": model_name,
            "version": version,
            "stage": stage
        }
    
    except Exception as e:
        logger.error(f"Failed to transition model: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=config["api"]["host"],
        port=config["api"]["port"],
        log_level=config["api"]["log_level"]
    )