"""
Model Deployment Module
Deploy trained models for inference
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import mlflow
from typing import Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InferenceRequest(BaseModel):
    """Inference request schema"""
    text: str
    max_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    num_return_sequences: int = 1


class InferenceResponse(BaseModel):
    """Inference response schema"""
    generated_text: List[str]
    input_text: str


class ModelDeployment:
    """Model deployment and inference handler"""
    
    def __init__(self, 
                 model_uri: str,
                 base_model_name: str = "gpt2-medium",
                 device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        """
        Initialize model deployment
        
        Args:
            model_uri: MLflow model URI (e.g., "models:/model-name/version")
            base_model_name: Base model name
            device: Device to load model on
        """
        self.model_uri = model_uri
        self.base_model_name = base_model_name
        self.device = device
        
        self.model = None
        self.tokenizer = None
        
        self._load_model()
    
    def _load_model(self):
        """Load model from MLflow"""
        try:
            logger.info(f"Loading model from {self.model_uri}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Try to load LoRA adapter from MLflow
            try:
                # Download model artifacts
                model_path = mlflow.artifacts.download_artifacts(self.model_uri)
                
                # Load base model
                base_model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    torch_dtype=torch.float16,
                    device_map=self.device
                )
                
                # Load LoRA adapter
                self.model = PeftModel.from_pretrained(
                    base_model,
                    model_path,
                    torch_dtype=torch.float16
                )
                
                logger.info("LoRA model loaded successfully")
                
            except Exception as e:
                logger.warning(f"Failed to load LoRA model: {e}")
                logger.info("Loading full model instead...")
                
                # Load full model
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.base_model_name,
                    torch_dtype=torch.float16,
                    device_map=self.device
                )
            
            # Set to evaluation mode
            self.model.eval()
            
            logger.info(f"Model loaded on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def generate(self, 
                text: str,
                max_length: int = 100,
                temperature: float = 0.7,
                top_p: float = 0.9,
                top_k: int = 50,
                num_return_sequences: int = 1) -> List[str]:
        """
        Generate text using the model
        
        Args:
            text: Input text prompt
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            num_return_sequences: Number of sequences to generate
            
        Returns:
            List of generated texts
        """
        try:
            # Tokenize input
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_length=max_length,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    num_return_sequences=num_return_sequences,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode outputs
            generated_texts = [
                self.tokenizer.decode(output, skip_special_tokens=True)
                for output in outputs
            ]
            
            return generated_texts
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise
    
    def predict_sentiment(self, text: str) -> dict:
        """
        Predict sentiment for text (IMDB-specific)
        
        Args:
            text: Input review text
            
        Returns:
            Sentiment prediction
        """
        # Create prompt
        prompt = f"Review: {text}\nSentiment:"
        
        # Generate
        generated = self.generate(
            prompt,
            max_length=len(prompt.split()) + 5,
            temperature=0.3,
            num_return_sequences=1
        )[0]
        
        # Extract sentiment
        sentiment_text = generated.split("Sentiment:")[-1].strip().lower()
        
        if "positive" in sentiment_text:
            sentiment = "positive"
            confidence = 0.9  # Placeholder
        elif "negative" in sentiment_text:
            sentiment = "negative"
            confidence = 0.9
        else:
            sentiment = "neutral"
            confidence = 0.5
        
        return {
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
            "raw_output": generated
        }


# Create FastAPI app for model serving
def create_inference_app(model_uri: str, base_model_name: str = "gpt2-medium"):
    """
    Create FastAPI inference application
    
    Args:
        model_uri: MLflow model URI
        base_model_name: Base model name
        
    Returns:
        FastAPI application
    """
    app = FastAPI(
        title="LoRA Model Inference API",
        description="API for serving fine-tuned LoRA models",
        version="1.0.0"
    )
    
    # Initialize model deployment
    deployment = ModelDeployment(
        model_uri=model_uri,
        base_model_name=base_model_name
    )
    
    @app.get("/health")
    async def health():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "model_loaded": deployment.model is not None
        }
    
    @app.post("/generate", response_model=InferenceResponse)
    async def generate(request: InferenceRequest):
        """
        Generate text endpoint
        
        Args:
            request: Inference request
            
        Returns:
            Generated text
        """
        try:
            generated_texts = deployment.generate(
                text=request.text,
                max_length=request.max_length,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                num_return_sequences=request.num_return_sequences
            )
            
            return InferenceResponse(
                generated_text=generated_texts,
                input_text=request.text
            )
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/predict-sentiment")
    async def predict_sentiment(text: str):
        """
        Predict sentiment endpoint (IMDB-specific)
        
        Args:
            text: Review text
            
        Returns:
            Sentiment prediction
        """
        try:
            result = deployment.predict_sentiment(text)
            return result
            
        except Exception as e:
            logger.error(f"Sentiment prediction failed: {e}")
            raise HTTPException(status_code=500, detail=str(e))
    
    return app


if __name__ == "__main__":
    import uvicorn
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python deploy.py <model_uri> [base_model_name] [port]")
        print("Example: python deploy.py models:/gpt2-lora-sentiment/1 gpt2-medium 8001")
        sys.exit(1)
    
    model_uri = sys.argv[1]
    base_model_name = sys.argv[2] if len(sys.argv) > 2 else "gpt2-medium"
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8001
    
    # Create app
    app = create_inference_app(model_uri, base_model_name)
    
    # Run server
    logger.info(f"Starting inference server on port {port}")
    uvicorn.run(app, host="0.0.0.0", port=port)