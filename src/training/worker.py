"""
Training Worker
Standalone worker for processing training jobs from queue
"""

import os
import sys
import yaml
import time
import logging
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.mlflow_tracker import MLflowTracker
from src.data.data_manager import DataManager
from src.training.trainer import LoRATrainer
from transformers import AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main worker loop"""
    logger.info("Training worker starting...")
    
    # Load configuration
    config_path = os.getenv("CONFIG_PATH", "./config.yaml")
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Configuration loaded from {config_path}")
    logger.info(f"MLflow tracking URI: {config['mlflow']['tracking_uri']}")
    
    # Keep worker alive
    logger.info("Worker ready. Waiting for training tasks...")
    
    while True:
        try:
            # In a production system, this would poll a queue (e.g., Redis, RabbitMQ)
            # For this example, we'll just keep the worker alive
            time.sleep(10)
            
        except KeyboardInterrupt:
            logger.info("Worker shutting down...")
            break
        except Exception as e:
            logger.error(f"Worker error: {e}")
            time.sleep(5)


def run_single_training_job(job_config: dict):
    """
    Execute a single training job
    
    Args:
        job_config: Job configuration dictionary
    """
    try:
        logger.info("Starting training job...")
        
        # Initialize MLflow tracker
        mlflow_tracker = MLflowTracker(
            tracking_uri=job_config["mlflow"]["tracking_uri"],
            experiment_name=job_config["mlflow"]["experiment_name"]
        )
        
        # Start run
        run_name = job_config.get("run_name", "training_job")
        tags = job_config.get("tags", {})
        mlflow_tracker.start_run(run_name=run_name, tags=tags)
        
        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            job_config["model"]["tokenizer_name"]
        )
        
        # Initialize data manager
        data_manager = DataManager(
            tokenizer=tokenizer,
            max_length=job_config["model"]["max_length"]
        )
        
        # Load dataset
        dataset_name = job_config.get("dataset_name", "imdb")
        logger.info(f"Loading dataset: {dataset_name}")
        
        if dataset_name == "imdb":
            data_manager.load_imdb_dataset(
                max_samples=job_config.get("max_samples")
            )
        else:
            dataset_path = job_config.get("dataset_path")
            data_manager.load_custom_dataset(dataset_path)
        
        # Log dataset info
        mlflow_tracker.log_dataset_info(data_manager.get_dataset_statistics())
        
        # Tokenize dataset
        logger.info("Tokenizing dataset...")
        tokenized_dataset = data_manager.tokenize_dataset(
            preprocessing_type="causal_lm",
            num_proc=4
        )
        
        # Initialize trainer
        logger.info("Initializing trainer...")
        trainer = LoRATrainer(
            config=job_config,
            mlflow_tracker=mlflow_tracker,
            data_manager=data_manager
        )
        
        # Load model and setup LoRA
        logger.info("Loading model...")
        trainer.load_model_and_tokenizer()
        
        logger.info("Setting up LoRA...")
        trainer.setup_lora()
        
        # Train
        logger.info("Training model...")
        train_result = trainer.train(tokenized_dataset)
        
        # Evaluate
        logger.info("Evaluating model...")
        eval_results = trainer.evaluate(tokenized_dataset)
        
        # Save model
        output_dir = job_config.get("output_dir", "./outputs/model")
        logger.info(f"Saving model to {output_dir}")
        trainer.save_model(output_dir)
        
        # Create plots
        logger.info("Creating training plots...")
        trainer.create_training_plots(f"{output_dir}/plots")
        
        # Register model
        if job_config["lora"]["enabled"]:
            logger.info("Registering model in MLflow...")
            model_uri = f"runs:/{mlflow_tracker.run_id}/model"
            mlflow_tracker.register_model(
                model_uri=model_uri,
                model_name=job_config["mlflow"]["registered_model_name"],
                tags=tags,
                description=f"LoRA fine-tuned model - {run_name}"
            )
        
        # End run
        mlflow_tracker.end_run(status="FINISHED")
        
        logger.info("Training job completed successfully!")
        logger.info(f"Final test loss: {eval_results.get('eval_loss', 'N/A')}")
        logger.info(f"Test perplexity: {eval_results.get('test_perplexity', 'N/A')}")
        
        return {
            "status": "success",
            "run_id": mlflow_tracker.run_id,
            "metrics": eval_results
        }
    
    except Exception as e:
        logger.error(f"Training job failed: {e}", exc_info=True)
        
        # End run with failure
        if mlflow_tracker.current_run:
            mlflow_tracker.end_run(status="FAILED")
        
        return {
            "status": "failed",
            "error": str(e)
        }


if __name__ == "__main__":
    # Check if running as worker or single job
    if len(sys.argv) > 1 and sys.argv[1] == "--job":
        # Run single job mode
        config_path = sys.argv[2] if len(sys.argv) > 2 else "./config.yaml"
        with open(config_path) as f:
            config = yaml.safe_load(f)
        
        result = run_single_training_job(config)
        sys.exit(0 if result["status"] == "success" else 1)
    else:
        # Run worker mode
        main()