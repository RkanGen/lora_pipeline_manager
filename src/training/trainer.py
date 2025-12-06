"""
LoRA/SFT Training Module
Handles model training with LoRA and full fine-tuning support
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
    prepare_model_for_kbit_training
)
from transformers import BitsAndBytesConfig
from typing import Dict, Any, Optional
import numpy as np
from pathlib import Path
import logging
import os

from ..mlflow_tracker import MLflowTracker
from ..data.data_manager import DataManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LoRATrainer:
    """Trainer for LoRA and full SFT fine-tuning"""
    
    def __init__(self, 
                 config: Dict[str, Any],
                 mlflow_tracker: MLflowTracker,
                 data_manager: DataManager):
        """
        Initialize trainer
        
        Args:
            config: Configuration dictionary
            mlflow_tracker: MLflow tracker instance
            data_manager: Data manager instance
        """
        self.config = config
        self.mlflow_tracker = mlflow_tracker
        self.data_manager = data_manager
        
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
        # Training history
        self.training_history = {
            "train_loss": [],
            "eval_loss": [],
            "learning_rates": [],
            "perplexity": []
        }
    
    def load_model_and_tokenizer(self):
        """Load model and tokenizer with optional quantization"""
        model_name = self.config["model"]["name"]
        logger.info(f"Loading model: {model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["model"]["tokenizer_name"]
        )
        
        # Set padding token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Quantization config
        quantization_config = None
        if self.config["model"].get("load_in_4bit", False):
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type=self.config["quantization"]["bnb_4bit_quant_type"],
                bnb_4bit_use_double_quant=self.config["quantization"]["bnb_4bit_use_double_quant"]
            )
            logger.info("Using 4-bit quantization")
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map=self.config["model"]["device_map"],
            trust_remote_code=True,
            torch_dtype=torch.float16 if self.config["training"]["fp16"] else torch.float32,
            attn_implementation="flash_attention_2" if self.config["model"].get("use_flash_attention", False) else None
        )
        
        # Prepare for k-bit training if quantized
        if quantization_config:
            self.model = prepare_model_for_kbit_training(self.model)
        
        # Enable gradient checkpointing
        if self.config["training"].get("gradient_checkpointing", False):
            self.model.gradient_checkpointing_enable()
        
        logger.info(f"Model loaded: {self.model.num_parameters():,} parameters")
        
        # Log model info to MLflow
        self.mlflow_tracker.log_model_info({
            "name": model_name,
            "total_params": self.model.num_parameters(),
            "dtype": str(self.model.dtype),
            "device_map": str(self.config["model"]["device_map"])
        })
    
    def setup_lora(self) -> PeftModel:
        """
        Setup LoRA configuration and apply to model
        
        Returns:
            PEFT model with LoRA adapters
        """
        if not self.config["lora"]["enabled"]:
            logger.info("LoRA is disabled, using full fine-tuning")
            return self.model
        
        logger.info("Setting up LoRA configuration...")
        
        # Create LoRA config
        lora_config = LoraConfig(
            r=self.config["lora"]["r"],
            lora_alpha=self.config["lora"]["lora_alpha"],
            target_modules=self.config["lora"]["target_modules"],
            lora_dropout=self.config["lora"]["lora_dropout"],
            bias=self.config["lora"]["bias"],
            task_type=TaskType.CAUSAL_LM
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        
        # Log trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in self.model.parameters())
        trainable_percent = 100 * trainable_params / all_params
        
        logger.info(f"Trainable parameters: {trainable_params:,} ({trainable_percent:.2f}%)")
        logger.info(f"All parameters: {all_params:,}")
        
        # Log LoRA config to MLflow
        self.mlflow_tracker.log_lora_config({
            "r": self.config["lora"]["r"],
            "alpha": self.config["lora"]["lora_alpha"],
            "dropout": self.config["lora"]["lora_dropout"],
            "trainable_params": trainable_params,
            "trainable_percent": trainable_percent,
            "target_modules": str(self.config["lora"]["target_modules"])
        })
        
        return self.model
    
    def create_training_arguments(self) -> TrainingArguments:
        """
        Create training arguments
        
        Returns:
            TrainingArguments instance
        """
        training_config = self.config["training"]
        
        args = TrainingArguments(
            output_dir=training_config["output_dir"],
            num_train_epochs=training_config["num_train_epochs"],
            per_device_train_batch_size=training_config["per_device_train_batch_size"],
            per_device_eval_batch_size=training_config["per_device_eval_batch_size"],
            gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
            learning_rate=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"],
            warmup_steps=training_config["warmup_steps"],
            max_grad_norm=training_config["max_grad_norm"],
            
            # Optimization
            fp16=training_config["fp16"],
            bf16=training_config.get("bf16", False),
            gradient_checkpointing=training_config["gradient_checkpointing"],
            optim=training_config.get("optim", "adamw_torch"),
            
            # Evaluation
            evaluation_strategy=training_config["evaluation_strategy"],
            eval_steps=training_config["eval_steps"],
            save_strategy=training_config["save_strategy"],
            save_steps=training_config["save_steps"],
            save_total_limit=training_config["save_total_limit"],
            load_best_model_at_end=training_config["load_best_model_at_end"],
            metric_for_best_model=training_config["metric_for_best_model"],
            
            # Logging
            logging_steps=training_config["logging_steps"],
            logging_first_step=training_config["logging_first_step"],
            report_to=["none"],  # We handle MLflow manually
            
            # Other
            remove_unused_columns=False,
            push_to_hub=False,
            disable_tqdm=False
        )
        
        # Log training config to MLflow
        self.mlflow_tracker.log_training_config({
            "epochs": training_config["num_train_epochs"],
            "batch_size": training_config["per_device_train_batch_size"],
            "learning_rate": training_config["learning_rate"],
            "weight_decay": training_config["weight_decay"],
            "warmup_steps": training_config["warmup_steps"],
            "gradient_accumulation": training_config["gradient_accumulation_steps"],
            "fp16": training_config["fp16"],
            "optimizer": training_config.get("optim", "adamw_torch")
        })
        
        return args
    
    def compute_metrics(self, eval_pred) -> Dict[str, float]:
        """
        Compute evaluation metrics
        
        Args:
            eval_pred: Predictions and labels
            
        Returns:
            Dictionary of metrics
        """
        predictions, labels = eval_pred
        
        # For language modeling, we typically use loss and perplexity
        # Loss is computed by the Trainer, so we just add perplexity here
        
        return {}
    
    def train(self, tokenized_dataset):
        """
        Execute training
        
        Args:
            tokenized_dataset: Tokenized dataset
        """
        logger.info("Starting training...")
        
        # Create data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False  # Causal LM, not masked LM
        )
        
        # Create training arguments
        training_args = self.create_training_arguments()
        
        # Custom callback for MLflow logging
        class MLflowLoggingCallback(TrainerCallback):
            def __init__(self, mlflow_tracker, training_history):
                self.mlflow_tracker = mlflow_tracker
                self.training_history = training_history
            
            def on_log(self, args, state, control, logs=None, **kwargs):
                if logs:
                    step = state.global_step
                    
                    # Log to MLflow
                    metrics = {}
                    if "loss" in logs:
                        metrics["train_loss"] = logs["loss"]
                        self.training_history["train_loss"].append(logs["loss"])
                    if "eval_loss" in logs:
                        metrics["eval_loss"] = logs["eval_loss"]
                        self.training_history["eval_loss"].append(logs["eval_loss"])
                        
                        # Compute perplexity
                        perplexity = np.exp(logs["eval_loss"])
                        metrics["perplexity"] = perplexity
                        self.training_history["perplexity"].append(perplexity)
                    
                    if "learning_rate" in logs:
                        metrics["learning_rate"] = logs["learning_rate"]
                        self.training_history["learning_rates"].append(logs["learning_rate"])
                    
                    # Log to MLflow
                    if metrics:
                        self.mlflow_tracker.log_metrics(metrics, step=step)
        
        from transformers import TrainerCallback
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset["train"],
            eval_dataset=tokenized_dataset["validation"],
            data_collator=data_collator,
            callbacks=[
                MLflowLoggingCallback(self.mlflow_tracker, self.training_history),
                EarlyStoppingCallback(early_stopping_patience=3)
            ]
        )
        
        # Train
        train_result = self.trainer.train()
        
        # Log final metrics
        final_metrics = {
            "final_train_loss": train_result.training_loss,
            "training_time": train_result.metrics["train_runtime"],
            "samples_per_second": train_result.metrics["train_samples_per_second"]
        }
        self.mlflow_tracker.log_metrics(final_metrics)
        
        logger.info("Training completed!")
        return train_result
    
    def evaluate(self, tokenized_dataset):
        """
        Evaluate model on test set
        
        Args:
            tokenized_dataset: Tokenized dataset
            
        Returns:
            Evaluation metrics
        """
        if "test" not in tokenized_dataset:
            logger.warning("No test set available")
            return {}
        
        logger.info("Evaluating model on test set...")
        
        eval_results = self.trainer.evaluate(tokenized_dataset["test"])
        
        # Compute perplexity
        eval_results["test_perplexity"] = np.exp(eval_results["eval_loss"])
        
        # Log to MLflow
        test_metrics = {
            f"test_{k}": v for k, v in eval_results.items()
        }
        self.mlflow_tracker.log_metrics(test_metrics)
        
        logger.info(f"Test results: {eval_results}")
        return eval_results
    
    def save_model(self, output_dir: str):
        """
        Save model and tokenizer
        
        Args:
            output_dir: Output directory
        """
        logger.info(f"Saving model to {output_dir}")
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        if self.config["lora"]["enabled"]:
            # Save LoRA adapter
            self.model.save_pretrained(output_dir)
            logger.info("LoRA adapter saved")
        else:
            # Save full model
            self.trainer.save_model(output_dir)
            logger.info("Full model saved")
        
        # Save tokenizer
        self.tokenizer.save_pretrained(output_dir)
        logger.info("Tokenizer saved")
        
        # Log to MLflow
        self.mlflow_tracker.log_artifacts_dir(output_dir, "model")
    
    def create_training_plots(self, output_dir: str = "./plots"):
        """
        Create and save training plots
        
        Args:
            output_dir: Output directory for plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Loss plot
        if self.training_history["train_loss"] and self.training_history["eval_loss"]:
            self.mlflow_tracker.log_training_plot(
                self.training_history["train_loss"],
                self.training_history["eval_loss"],
                save_path=str(output_path / "training_loss.png")
            )
        
        # Perplexity plot
        if self.training_history["perplexity"]:
            self.mlflow_tracker.log_perplexity_plot(
                self.training_history["perplexity"],
                save_path=str(output_path / "perplexity.png")
            )
        
        logger.info(f"Training plots saved to {output_dir}")