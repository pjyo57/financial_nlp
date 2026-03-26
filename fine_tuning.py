"""
Fine-tuning Service
Handles model fine-tuning for domain-specific tasks
"""
import os
import json
import pickle
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, DataCollatorWithPadding
)
import torch
from torch.utils.data import Dataset
from config.settings import settings
import logging

logger = logging.getLogger(__name__)

class FineTuningDataset(Dataset):
    """Custom dataset for fine-tuning"""
    
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class FineTuningService:
    """Service for fine-tuning NLP models"""
    
    def __init__(self):
        self.models = {}
        self.tokenizers = {}
        self.training_history = {}
        self.model_configs = {
            'sentiment_analysis': {
                'base_model': 'cardiffnlp/twitter-roberta-base-sentiment-latest',
                'num_labels': 3,
                'task_type': 'classification'
            },
            'fraud_detection': {
                'base_model': 'bert-base-uncased',
                'num_labels': 2,
                'task_type': 'classification'
            },
            'text_classification': {
                'base_model': 'distilbert-base-uncased',
                'num_labels': 5,
                'task_type': 'classification'
            }
        }
    
    async def fine_tune_model(
        self,
        model_name: str,
        training_data: List[Dict[str, Any]],
        validation_data: Optional[List[Dict[str, Any]]] = None,
        training_args: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Fine-tune a model with provided data"""
        
        logger.info(f"Starting fine-tuning for model: {model_name}")
        
        try:
            # Validate model configuration
            if model_name not in self.model_configs:
                raise ValueError(f"Unknown model: {model_name}")
            
            config = self.model_configs[model_name]
            
            # Prepare data
            train_texts, train_labels = self._prepare_training_data(training_data)
            
            if validation_data:
                val_texts, val_labels = self._prepare_training_data(validation_data)
            else:
                # Split training data
                train_texts, val_texts, train_labels, val_labels = train_test_split(
                    train_texts, train_labels, test_size=0.2, random_state=42
                )
            
            # Initialize tokenizer and model
            tokenizer = AutoTokenizer.from_pretrained(config['base_model'])
            model = AutoModelForSequenceClassification.from_pretrained(
                config['base_model'],
                num_labels=config['num_labels']
            )
            
            # Create datasets
            train_dataset = FineTuningDataset(train_texts, train_labels, tokenizer)
            val_dataset = FineTuningDataset(val_texts, val_labels, tokenizer)
            
            # Set up training arguments
            default_args = {
                'output_dir': os.path.join(settings.fine_tuned_model_dir, model_name),
                'num_train_epochs': 3,
                'per_device_train_batch_size': 16,
                'per_device_eval_batch_size': 16,
                'warmup_steps': 500,
                'weight_decay': 0.01,
                'logging_dir': os.path.join(settings.fine_tuned_model_dir, model_name, 'logs'),
                'logging_steps': 10,
                'eval_steps': 100,
                'save_steps': 100,
                'evaluation_strategy': 'steps',
                'save_strategy': 'steps',
                'load_best_model_at_end': True,
                'metric_for_best_model': 'eval_accuracy',
                'greater_is_better': True,
            }
            
            if training_args:
                default_args.update(training_args)
            
            training_arguments = TrainingArguments(**default_args)
            
            # Initialize trainer
            trainer = Trainer(
                model=model,
                args=training_arguments,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                tokenizer=tokenizer,
                data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
                compute_metrics=self._compute_metrics
            )
            
            # Start training
            training_result = trainer.train()
            
            # Evaluate model
            eval_results = trainer.evaluate()
            
            # Save model and tokenizer
            model_path = os.path.join(settings.fine_tuned_model_dir, model_name)
            os.makedirs(model_path, exist_ok=True)
            
            trainer.save_model(model_path)
            tokenizer.save_pretrained(model_path)
            
            # Store in memory
            self.models[model_name] = model
            self.tokenizers[model_name] = tokenizer
            
            # Save training history
            self.training_history[model_name] = {
                'training_loss': training_result.training_loss,
                'eval_results': eval_results,
                'training_data_size': len(train_texts),
                'validation_data_size': len(val_texts),
                'model_path': model_path,
                'timestamp': datetime.now().isoformat()
            }
            
            logger.info(f"Fine-tuning completed for model: {model_name}")
            
            return {
                'status': 'success',
                'model_name': model_name,
                'training_loss': training_result.training_loss,
                'eval_accuracy': eval_results.get('eval_accuracy', 0),
                'eval_f1': eval_results.get('eval_f1', 0),
                'model_path': model_path,
                'training_data_size': len(train_texts),
                'validation_data_size': len(val_texts)
            }
            
        except Exception as e:
            logger.error(f"Error fine-tuning model {model_name}: {e}")
            return {
                'status': 'error',
                'error': str(e)
            }
    
    def _prepare_training_data(self, data: List[Dict[str, Any]]) -> Tuple[List[str], List[int]]:
        """Prepare training data from input format"""
        
        texts = []
        labels = []
        
        for item in data:
            if 'text' in item and 'label' in item:
                texts.append(str(item['text']))
                
                # Convert label to integer if it's a string
                if isinstance(item['label'], str):
                    label_map = {
                        'negative': 0, 'neutral': 1, 'positive': 2,
                        'fraud': 1, 'legitimate': 0, 'normal': 0,
                        'low': 0, 'medium': 1, 'high': 2, 'critical': 3
                    }
                    labels.append(label_map.get(item['label'].lower(), 0))
                else:
                    labels.append(int(item['label']))
        
        return texts, labels
    
    def _compute_metrics(self, eval_pred):
        """Compute evaluation metrics"""
        
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        precision = precision_score(labels, predictions, average='weighted')
        recall = recall_score(labels, predictions, average='weighted')
        f1 = f1_score(labels, predictions, average='weighted')
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    
    async def predict_with_fine_tuned_model(
        self,
        model_name: str,
        texts: List[str]
    ) -> List[Dict[str, Any]]:
        """Make predictions with fine-tuned model"""
        
        if model_name not in self.models:
            await self.load_fine_tuned_model(model_name)
        
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        tokenizer = self.tokenizers[model_name]
        
        predictions = []
        
        for text in texts:
            # Tokenize input
            inputs = tokenizer(
                text,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors='pt'
            )
            
            # Make prediction
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = torch.nn.functional.softmax(logits, dim=-1)
                predicted_class = torch.argmax(probabilities, dim=-1)
            
            predictions.append({
                'text': text,
                'predicted_class': predicted_class.item(),
                'probabilities': probabilities.squeeze().tolist(),
                'confidence': probabilities.max().item()
            })
        
        return predictions
    
    async def load_fine_tuned_model(self, model_name: str) -> bool:
        """Load a fine-tuned model from disk"""
        
        model_path = os.path.join(settings.fine_tuned_model_dir, model_name)
        
        if not os.path.exists(model_path):
            logger.warning(f"Fine-tuned model not found: {model_path}")
            return False
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForSequenceClassification.from_pretrained(model_path)
            
            self.models[model_name] = model
            self.tokenizers[model_name] = tokenizer
            
            logger.info(f"Loaded fine-tuned model: {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading fine-tuned model {model_name}: {e}")
            return False
    
    async def evaluate_model(
        self,
        model_name: str,
        test_data: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate a fine-tuned model"""
        
        if model_name not in self.models:
            await self.load_fine_tuned_model(model_name)
        
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        # Prepare test data
        test_texts, test_labels = self._prepare_training_data(test_data)
        
        # Make predictions
        predictions = await self.predict_with_fine_tuned_model(model_name, test_texts)
        predicted_labels = [pred['predicted_class'] for pred in predictions]
        
        # Calculate metrics
        accuracy = accuracy_score(test_labels, predicted_labels)
        precision = precision_score(test_labels, predicted_labels, average='weighted')
        recall = recall_score(test_labels, predicted_labels, average='weighted')
        f1 = f1_score(test_labels, predicted_labels, average='weighted')
        
        return {
            'model_name': model_name,
            'test_data_size': len(test_data),
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'detailed_predictions': predictions
        }
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a model"""
        
        info = {
            'model_name': model_name,
            'is_loaded': model_name in self.models,
            'config': self.model_configs.get(model_name, {}),
            'training_history': self.training_history.get(model_name, {}),
            'model_path': os.path.join(settings.fine_tuned_model_dir, model_name)
        }
        
        # Check if model exists on disk
        info['exists_on_disk'] = os.path.exists(info['model_path'])
        
        return info
    
    def list_available_models(self) -> List[str]:
        """List all available models"""
        return list(self.model_configs.keys())
    
    def list_fine_tuned_models(self) -> List[str]:
        """List all fine-tuned models on disk"""
        
        if not os.path.exists(settings.fine_tuned_model_dir):
            return []
        
        models = []
        for item in os.listdir(settings.fine_tuned_model_dir):
            model_path = os.path.join(settings.fine_tuned_model_dir, item)
            if os.path.isdir(model_path):
                # Check if it contains model files
                if any(f.endswith(('.bin', '.safetensors')) for f in os.listdir(model_path)):
                    models.append(item)
        
        return models
    
    async def delete_fine_tuned_model(self, model_name: str) -> bool:
        """Delete a fine-tuned model"""
        
        model_path = os.path.join(settings.fine_tuned_model_dir, model_name)
        
        if not os.path.exists(model_path):
            return False
        
        try:
            import shutil
            shutil.rmtree(model_path)
            
            # Remove from memory
            if model_name in self.models:
                del self.models[model_name]
            if model_name in self.tokenizers:
                del self.tokenizers[model_name]
            if model_name in self.training_history:
                del self.training_history[model_name]
            
            logger.info(f"Deleted fine-tuned model: {model_name}")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting fine-tuned model {model_name}: {e}")
            return False
    
    def get_training_statistics(self) -> Dict[str, Any]:
        """Get training statistics"""
        
        stats = {
            'total_models': len(self.model_configs),
            'loaded_models': len(self.models),
            'fine_tuned_models': len(self.training_history),
            'model_details': []
        }
        
        for model_name in self.model_configs:
            model_info = self.get_model_info(model_name)
            stats['model_details'].append(model_info)
        
        return stats
