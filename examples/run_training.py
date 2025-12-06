"""
Example Training Script
Demonstrates how to run a training job programmatically
"""

import requests
import json
import time
from typing import Dict, Any

# API configuration
API_URL = "http://localhost:8000"


def start_training_job(config: Dict[str, Any]) -> str:
    """
    Start a training job via API
    
    Args:
        config: Training configuration
        
    Returns:
        Job ID
    """
    response = requests.post(
        f"{API_URL}/training/start",
        json=config
    )
    response.raise_for_status()
    
    result = response.json()
    job_id = result["job_id"]
    print(f"Training job started: {job_id}")
    
    return job_id


def check_job_status(job_id: str) -> Dict[str, Any]:
    """
    Check training job status
    
    Args:
        job_id: Job ID
        
    Returns:
        Job status information
    """
    response = requests.get(f"{API_URL}/training/jobs/{job_id}")
    response.raise_for_status()
    
    return response.json()


def wait_for_completion(job_id: str, check_interval: int = 30):
    """
    Wait for training job to complete
    
    Args:
        job_id: Job ID
        check_interval: Check interval in seconds
    """
    print(f"Waiting for job {job_id} to complete...")
    
    while True:
        status = check_job_status(job_id)
        
        print(f"Status: {status['status']}")
        
        if status["status"] in ["completed", "failed"]:
            break
        
        time.sleep(check_interval)
    
    if status["status"] == "completed":
        print("Training completed successfully!")
        print(f"Metrics: {json.dumps(status.get('metrics', {}), indent=2)}")
    else:
        print(f"Training failed: {status.get('error', 'Unknown error')}")


def main():
    """Main execution"""
    
    # Example 1: Basic LoRA training
    print("=" * 60)
    print("Example 1: Basic LoRA Training on IMDB")
    print("=" * 60)
    
    config_basic = {
        "run_name": "lora-imdb-basic",
        "dataset_name": "imdb",
        "use_lora": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "num_epochs": 3,
        "learning_rate": 2e-4,
        "batch_size": 4,
        "max_samples": 1000,  # Quick test with 1000 samples
        "use_4bit": True,
        "use_flash_attention": True,
        "tags": {
            "experiment": "basic-lora",
            "purpose": "testing"
        }
    }
    
    job_id_1 = start_training_job(config_basic)
    wait_for_completion(job_id_1)
    
    print("\n" + "=" * 60)
    print("Example 2: Full Fine-tuning with Different Hyperparameters")
    print("=" * 60)
    
    # Example 2: Full fine-tuning (no LoRA)
    config_full = {
        "run_name": "full-finetuning-imdb",
        "dataset_name": "imdb",
        "use_lora": False,  # Disable LoRA for full fine-tuning
        "num_epochs": 2,
        "learning_rate": 5e-5,
        "batch_size": 2,
        "max_samples": 500,
        "use_4bit": False,
        "gradient_checkpointing": True,
        "tags": {
            "experiment": "full-finetuning",
            "purpose": "comparison"
        }
    }
    
    job_id_2 = start_training_job(config_full)
    wait_for_completion(job_id_2)
    
    print("\n" + "=" * 60)
    print("Example 3: High-Rank LoRA")
    print("=" * 60)
    
    # Example 3: High-rank LoRA
    config_high_rank = {
        "run_name": "lora-imdb-rank64",
        "dataset_name": "imdb",
        "use_lora": True,
        "lora_r": 64,  # Higher rank
        "lora_alpha": 128,
        "lora_dropout": 0.1,
        "num_epochs": 3,
        "learning_rate": 1e-4,
        "batch_size": 4,
        "max_samples": 1000,
        "use_4bit": True,
        "tags": {
            "experiment": "high-rank-lora",
            "lora_rank": "64"
        }
    }
    
    job_id_3 = start_training_job(config_high_rank)
    wait_for_completion(job_id_3)
    
    # Get all runs and compare
    print("\n" + "=" * 60)
    print("Comparing All Runs")
    print("=" * 60)
    
    runs_response = requests.get(f"{API_URL}/experiments/runs?limit=10")
    runs = runs_response.json()["runs"]
    
    print(f"\nTotal runs: {len(runs)}")
    print("\nRun Summary:")
    print("-" * 100)
    print(f"{'Run Name':<30} {'Status':<15} {'Eval Loss':<15} {'Perplexity':<15}")
    print("-" * 100)
    
    for run in runs:
        run_name = run.get("run_name", "N/A")
        status = run.get("status", "N/A")
        eval_loss = run.get("metrics", {}).get("eval_loss", "N/A")
        perplexity = run.get("metrics", {}).get("test_perplexity", "N/A")
        
        print(f"{run_name:<30} {status:<15} {str(eval_loss):<15} {str(perplexity):<15}")
    
    # Get best run
    print("\n" + "=" * 60)
    print("Best Run (by eval_loss)")
    print("=" * 60)
    
    best_run_response = requests.get(f"{API_URL}/experiments/best-run?metric=eval_loss&order=ASC")
    best_run = best_run_response.json()
    
    print(f"\nBest Run ID: {best_run['run_id']}")
    print(f"Metrics: {json.dumps(best_run['metrics'], indent=2)}")
    print(f"Parameters: {json.dumps(best_run['params'], indent=2)}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()