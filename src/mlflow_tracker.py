"""
MLflow Tracking and Model Registry Module
Handles experiment tracking, metric logging, and model registration
"""

import mlflow
import mlflow.pytorch
from mlflow.tracking import MlflowClient
from typing import Dict, Any, Optional, List
import os
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLflowTracker:
    """Centralized MLflow tracking and model registry manager"""
    
    def __init__(self, 
                 tracking_uri: str = "http://localhost:5000",
                 experiment_name: str = "lora-finetuning"):
        """
        Initialize MLflow tracker
        
        Args:
            tracking_uri: MLflow tracking server URI
            experiment_name: Name of the MLflow experiment
        """
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        
        # Set tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        
        # Create or get experiment
        try:
            self.experiment_id = mlflow.create_experiment(experiment_name)
            logger.info(f"Created new experiment: {experiment_name}")
        except Exception:
            self.experiment = mlflow.get_experiment_by_name(experiment_name)
            self.experiment_id = self.experiment.experiment_id
            logger.info(f"Using existing experiment: {experiment_name}")
        
        mlflow.set_experiment(experiment_name)
        
        # Initialize MLflow client
        self.client = MlflowClient(tracking_uri=tracking_uri)
        
        self.current_run = None
        self.run_id = None
    
    def start_run(self, 
                  run_name: Optional[str] = None,
                  tags: Optional[Dict[str, str]] = None) -> str:
        """
        Start a new MLflow run
        
        Args:
            run_name: Name for the run
            tags: Dictionary of tags to add to the run
            
        Returns:
            Run ID
        """
        self.current_run = mlflow.start_run(run_name=run_name)
        self.run_id = self.current_run.info.run_id
        
        # Add tags
        if tags:
            for key, value in tags.items():
                mlflow.set_tag(key, value)
        
        logger.info(f"Started MLflow run: {self.run_id}")
        return self.run_id
    
    def log_params(self, params: Dict[str, Any]):
        """
        Log parameters to MLflow
        
        Args:
            params: Dictionary of parameters
        """
        for key, value in params.items():
            try:
                mlflow.log_param(key, value)
            except Exception as e:
                logger.warning(f"Failed to log param {key}: {e}")
    
    def log_metrics(self, 
                    metrics: Dict[str, float], 
                    step: Optional[int] = None):
        """
        Log metrics to MLflow
        
        Args:
            metrics: Dictionary of metrics
            step: Step number for the metrics
        """
        for key, value in metrics.items():
            try:
                mlflow.log_metric(key, value, step=step)
            except Exception as e:
                logger.warning(f"Failed to log metric {key}: {e}")
    
    def log_model_info(self, model_config: Dict[str, Any]):
        """
        Log model configuration information
        
        Args:
            model_config: Model configuration dictionary
        """
        model_params = {
            f"model_{k}": v 
            for k, v in model_config.items()
        }
        self.log_params(model_params)
    
    def log_training_config(self, training_config: Dict[str, Any]):
        """
        Log training configuration
        
        Args:
            training_config: Training configuration dictionary
        """
        training_params = {
            f"train_{k}": v 
            for k, v in training_config.items()
        }
        self.log_params(training_params)
    
    def log_lora_config(self, lora_config: Dict[str, Any]):
        """
        Log LoRA configuration
        
        Args:
            lora_config: LoRA configuration dictionary
        """
        lora_params = {
            f"lora_{k}": v 
            for k, v in lora_config.items()
        }
        self.log_params(lora_params)
    
    def log_dataset_info(self, dataset_info: Dict[str, Any]):
        """
        Log dataset information
        
        Args:
            dataset_info: Dataset information dictionary
        """
        dataset_params = {
            f"dataset_{k}": v 
            for k, v in dataset_info.items()
        }
        self.log_params(dataset_params)
    
    def log_artifact(self, artifact_path: str, artifact_name: Optional[str] = None):
        """
        Log artifact to MLflow
        
        Args:
            artifact_path: Path to the artifact file
            artifact_name: Optional name for the artifact in MLflow
        """
        try:
            mlflow.log_artifact(artifact_path, artifact_path=artifact_name)
            logger.info(f"Logged artifact: {artifact_path}")
        except Exception as e:
            logger.error(f"Failed to log artifact {artifact_path}: {e}")
    
    def log_artifacts_dir(self, dir_path: str, artifact_path: Optional[str] = None):
        """
        Log entire directory as artifacts
        
        Args:
            dir_path: Path to directory
            artifact_path: Path within MLflow artifacts
        """
        try:
            mlflow.log_artifacts(dir_path, artifact_path=artifact_path)
            logger.info(f"Logged artifacts directory: {dir_path}")
        except Exception as e:
            logger.error(f"Failed to log artifacts directory {dir_path}: {e}")
    
    def log_training_plot(self, 
                         train_losses: List[float], 
                         eval_losses: List[float],
                         save_path: str = "training_loss.png"):
        """
        Create and log training loss plot
        
        Args:
            train_losses: List of training losses
            eval_losses: List of evaluation losses
            save_path: Path to save the plot
        """
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss', alpha=0.7)
        plt.plot(eval_losses, label='Validation Loss', alpha=0.7)
        plt.xlabel('Step')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save and log
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.log_artifact(save_path, "plots")
        plt.close()
    
    def log_perplexity_plot(self,
                           perplexities: List[float],
                           save_path: str = "perplexity.png"):
        """
        Create and log perplexity plot
        
        Args:
            perplexities: List of perplexity values
            save_path: Path to save the plot
        """
        plt.figure(figsize=(10, 6))
        plt.plot(perplexities, label='Perplexity', color='orange', alpha=0.7)
        plt.xlabel('Step')
        plt.ylabel('Perplexity')
        plt.title('Model Perplexity Over Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        self.log_artifact(save_path, "plots")
        plt.close()
    
    def log_model(self, 
                  model: torch.nn.Module,
                  artifact_path: str = "model",
                  registered_model_name: Optional[str] = None):
        """
        Log PyTorch model to MLflow
        
        Args:
            model: PyTorch model to log
            artifact_path: Path for the model artifact
            registered_model_name: Name to register model in Model Registry
        """
        try:
            mlflow.pytorch.log_model(
                model,
                artifact_path=artifact_path,
                registered_model_name=registered_model_name
            )
            logger.info(f"Logged model to MLflow: {artifact_path}")
        except Exception as e:
            logger.error(f"Failed to log model: {e}")
    
    def log_lora_adapter(self, 
                        adapter_path: str,
                        artifact_name: str = "lora_adapter"):
        """
        Log LoRA adapter weights
        
        Args:
            adapter_path: Path to LoRA adapter directory
            artifact_name: Name for the artifact
        """
        try:
            self.log_artifacts_dir(adapter_path, artifact_path=artifact_name)
            logger.info(f"Logged LoRA adapter: {adapter_path}")
        except Exception as e:
            logger.error(f"Failed to log LoRA adapter: {e}")
    
    def register_model(self,
                      model_uri: str,
                      model_name: str,
                      tags: Optional[Dict[str, str]] = None,
                      description: Optional[str] = None) -> str:
        """
        Register model in MLflow Model Registry
        
        Args:
            model_uri: URI of the model to register
            model_name: Name for the registered model
            tags: Tags for the model version
            description: Description of the model
            
        Returns:
            Model version
        """
        try:
            result = mlflow.register_model(model_uri, model_name)
            version = result.version
            
            # Add tags and description
            if tags:
                for key, value in tags.items():
                    self.client.set_model_version_tag(
                        model_name, version, key, value
                    )
            
            if description:
                self.client.update_model_version(
                    model_name, version, description=description
                )
            
            logger.info(f"Registered model {model_name} version {version}")
            return version
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            return None
    
    def transition_model_stage(self,
                              model_name: str,
                              version: str,
                              stage: str):
        """
        Transition model to a different stage
        
        Args:
            model_name: Name of the registered model
            version: Version number
            stage: Target stage (Staging, Production, Archived)
        """
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage
            )
            logger.info(f"Transitioned {model_name} v{version} to {stage}")
        except Exception as e:
            logger.error(f"Failed to transition model stage: {e}")
    
    def get_best_run(self, 
                     metric: str = "eval_loss",
                     order_by: str = "ASC") -> Optional[Dict[str, Any]]:
        """
        Get the best run based on a metric
        
        Args:
            metric: Metric to optimize
            order_by: Sort order (ASC or DESC)
            
        Returns:
            Best run information
        """
        try:
            runs = self.client.search_runs(
                experiment_ids=[self.experiment_id],
                order_by=[f"metrics.{metric} {order_by}"],
                max_results=1
            )
            
            if runs:
                best_run = runs[0]
                return {
                    "run_id": best_run.info.run_id,
                    "metrics": best_run.data.metrics,
                    "params": best_run.data.params,
                    "tags": best_run.data.tags
                }
            return None
        except Exception as e:
            logger.error(f"Failed to get best run: {e}")
            return None
    
    def compare_runs(self, 
                    run_ids: List[str],
                    metrics: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Compare multiple runs
        
        Args:
            run_ids: List of run IDs to compare
            metrics: List of metrics to compare
            
        Returns:
            Comparison dictionary
        """
        comparison = {}
        
        for run_id in run_ids:
            try:
                run = self.client.get_run(run_id)
                comparison[run_id] = {
                    "metrics": run.data.metrics,
                    "params": run.data.params,
                    "tags": run.data.tags
                }
                
                # Filter metrics if specified
                if metrics:
                    comparison[run_id]["metrics"] = {
                        k: v for k, v in comparison[run_id]["metrics"].items()
                        if k in metrics
                    }
            except Exception as e:
                logger.error(f"Failed to get run {run_id}: {e}")
        
        return comparison
    
    def end_run(self, status: str = "FINISHED"):
        """
        End the current MLflow run
        
        Args:
            status: Run status (FINISHED, FAILED, KILLED)
        """
        if self.current_run:
            mlflow.end_run(status=status)
            logger.info(f"Ended MLflow run: {self.run_id} with status {status}")
            self.current_run = None
            self.run_id = None
    
    def get_artifact_uri(self) -> Optional[str]:
        """Get the artifact URI for the current run"""
        if self.current_run:
            return self.current_run.info.artifact_uri
        return None
    
    def __enter__(self):
        """Context manager entry"""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        if exc_type:
            self.end_run(status="FAILED")
        else:
            self.end_run(status="FINISHED")