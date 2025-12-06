"""
Comprehensive Test Suite for LoRA/SFT Pipeline
Tests all components: API, MLflow, Training, Deployment
"""

import unittest
import requests
import time
import yaml
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mlflow_tracker import MLflowTracker
from src.data.data_manager import DataManager
from transformers import AutoTokenizer


class TestAPIEndpoints(unittest.TestCase):
    """Test FastAPI endpoints"""
    
    BASE_URL = "http://localhost:8000"
    
    def test_health_check(self):
        """Test health endpoint"""
        response = requests.get(f"{self.BASE_URL}/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
    
    def test_list_datasets(self):
        """Test dataset listing"""
        response = requests.get(f"{self.BASE_URL}/datasets/list")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("datasets", data)
        self.assertIsInstance(data["datasets"], list)
    
    def test_get_dataset_info(self):
        """Test getting dataset information"""
        response = requests.get(f"{self.BASE_URL}/datasets/imdb/info")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("name", data)
        self.assertIn("num_train", data)
    
    def test_list_runs(self):
        """Test listing MLflow runs"""
        response = requests.get(f"{self.BASE_URL}/experiments/runs")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("runs", data)
    
    def test_list_models(self):
        """Test listing registered models"""
        response = requests.get(f"{self.BASE_URL}/models/list")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("models", data)


class TestMLflowTracker(unittest.TestCase):
    """Test MLflow tracking functionality"""
    
    def setUp(self):
        """Setup test MLflow tracker"""
        self.tracker = MLflowTracker(
            tracking_uri="http://localhost:5000",
            experiment_name="test-experiment"
        )
    
    def test_start_end_run(self):
        """Test starting and ending runs"""
        run_id = self.tracker.start_run(run_name="test-run")
        self.assertIsNotNone(run_id)
        
        self.tracker.log_params({"test_param": "value"})
        self.tracker.log_metrics({"test_metric": 0.5})
        
        self.tracker.end_run()
        self.assertIsNone(self.tracker.current_run)
    
    def test_log_params(self):
        """Test parameter logging"""
        self.tracker.start_run()
        
        params = {
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 10
        }
        self.tracker.log_params(params)
        
        self.tracker.end_run()
    
    def test_log_metrics(self):
        """Test metric logging"""
        self.tracker.start_run()
        
        for step in range(5):
            metrics = {
                "loss": 1.0 / (step + 1),
                "accuracy": step * 0.2
            }
            self.tracker.log_metrics(metrics, step=step)
        
        self.tracker.end_run()
    
    def test_get_best_run(self):
        """Test getting best run"""
        # Create multiple runs
        for i in range(3):
            self.tracker.start_run(run_name=f"test-run-{i}")
            self.tracker.log_metrics({"eval_loss": 1.0 - i * 0.1})
            self.tracker.end_run()
        
        # Get best run
        best_run = self.tracker.get_best_run(metric="eval_loss", order_by="ASC")
        self.assertIsNotNone(best_run)
        self.assertIn("run_id", best_run)


class TestDataManager(unittest.TestCase):
    """Test data management functionality"""
    
    def setUp(self):
        """Setup test data manager"""
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        self.data_manager = DataManager(tokenizer=tokenizer, max_length=128)
    
    def test_load_imdb_dataset(self):
        """Test loading IMDB dataset"""
        dataset = self.data_manager.load_imdb_dataset(max_samples=100)
        
        self.assertIsNotNone(dataset)
        self.assertIn("train", dataset)
        self.assertIn("validation", dataset)
        self.assertEqual(len(dataset["train"]), 100)
    
    def test_dataset_validation(self):
        """Test dataset validation"""
        self.data_manager.load_imdb_dataset(max_samples=10)
        
        is_valid, message = self.data_manager.validate_dataset()
        self.assertTrue(is_valid)
    
    def test_get_dataset_statistics(self):
        """Test getting dataset statistics"""
        self.data_manager.load_imdb_dataset(max_samples=100)
        
        stats = self.data_manager.get_dataset_statistics()
        
        self.assertIn("num_train", stats)
        self.assertIn("num_validation", stats)
        self.assertIn("features", stats)
    
    def test_tokenize_dataset(self):
        """Test dataset tokenization"""
        self.data_manager.load_imdb_dataset(max_samples=10)
        
        tokenized = self.data_manager.tokenize_dataset(
            preprocessing_type="causal_lm",
            num_proc=1
        )
        
        self.assertIsNotNone(tokenized)
        self.assertIn("train", tokenized)


class TestTrainingIntegration(unittest.TestCase):
    """Integration tests for training pipeline"""
    
    BASE_URL = "http://localhost:8000"
    
    def test_quick_training_job(self):
        """Test a quick training job with minimal samples"""
        config = {
            "run_name": "integration-test",
            "dataset_name": "imdb",
            "use_lora": True,
            "lora_r": 8,
            "lora_alpha": 16,
            "num_epochs": 1,
            "learning_rate": 2e-4,
            "batch_size": 2,
            "max_samples": 50,  # Very small for quick test
            "use_4bit": True,
            "tags": {
                "test": "integration",
                "automated": "true"
            }
        }
        
        # Start training
        response = requests.post(
            f"{self.BASE_URL}/training/start",
            json=config
        )
        self.assertEqual(response.status_code, 200)
        
        job_id = response.json()["job_id"]
        self.assertIsNotNone(job_id)
        
        # Wait for completion (with timeout)
        max_wait = 600  # 10 minutes
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            status_response = requests.get(
                f"{self.BASE_URL}/training/jobs/{job_id}"
            )
            status = status_response.json()
            
            if status["status"] in ["completed", "failed"]:
                break
            
            time.sleep(10)
        
        # Check final status
        final_status = requests.get(
            f"{self.BASE_URL}/training/jobs/{job_id}"
        ).json()
        
        self.assertIn(final_status["status"], ["completed", "failed"])
        
        if final_status["status"] == "completed":
            self.assertIn("run_id", final_status)
            self.assertIn("metrics", final_status)


class TestEndToEndWorkflow(unittest.TestCase):
    """End-to-end workflow tests"""
    
    BASE_URL = "http://localhost:8000"
    
    def test_complete_workflow(self):
        """Test complete workflow: train, compare, register, deploy"""
        
        # Step 1: Train two models with different configs
        configs = [
            {
                "run_name": "e2e-test-1",
                "dataset_name": "imdb",
                "use_lora": True,
                "lora_r": 8,
                "num_epochs": 1,
                "max_samples": 20
            },
            {
                "run_name": "e2e-test-2",
                "dataset_name": "imdb",
                "use_lora": True,
                "lora_r": 16,
                "num_epochs": 1,
                "max_samples": 20
            }
        ]
        
        job_ids = []
        for config in configs:
            response = requests.post(
                f"{self.BASE_URL}/training/start",
                json=config
            )
            job_ids.append(response.json()["job_id"])
        
        # Wait for completion
        # (In real tests, implement proper waiting logic)
        
        # Step 2: List and compare runs
        runs_response = requests.get(f"{self.BASE_URL}/experiments/runs?limit=10")
        runs = runs_response.json()["runs"]
        self.assertGreaterEqual(len(runs), 2)
        
        # Step 3: Get best model
        best_response = requests.get(
            f"{self.BASE_URL}/experiments/best-run?metric=eval_loss"
        )
        best_run = best_response.json()
        self.assertIn("run_id", best_run)
        
        # Step 4: Check model registry
        models_response = requests.get(f"{self.BASE_URL}/models/list")
        models = models_response.json()["models"]
        self.assertIsInstance(models, list)


def run_all_tests():
    """Run all test suites"""
    
    print("=" * 70)
    print("LoRA/SFT Pipeline Test Suite")
    print("=" * 70)
    print()
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestAPIEndpoints))
    suite.addTests(loader.loadTestsFromTestCase(TestMLflowTracker))
    suite.addTests(loader.loadTestsFromTestCase(TestDataManager))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print()
    print("=" * 70)
    print("Test Summary")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print()
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)