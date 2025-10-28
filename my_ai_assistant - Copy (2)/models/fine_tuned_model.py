import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import json
import logging
from typing import List, Dict, Tuple
import os

class QADataset(Dataset):
    """Dataset for fine-tuning on Q&A pairs"""
    
    def __init__(self, tokenizer, file_path: str, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # Load and prepare training data
        self._load_data(file_path)
    
    def _load_data(self, file_path: str):
        """Load training data from JSONL file"""
        if not os.path.exists(file_path):
            logging.warning(f"Training data file not found: {file_path}")
            return
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        item = json.loads(line)
                        if 'question' in item and 'answer' in item:
                            # Create positive example (question -> correct answer)
                            self.examples.append({
                                'question': item['question'],
                                'answer': item['answer'],
                                'label': 1  # Positive example
                            })
                            
                            # You could add negative examples here for contrastive learning
                            # For simplicity, we're using only positive examples
                            
                    except json.JSONDecodeError:
                        continue
        
        logging.info(f"Loaded {len(self.examples)} training examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Format as: "Question: [question] Answer: [answer]"
        text = f"Question: {example['question']} Answer: {example['answer']}"
        
        # Tokenize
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
            'labels': torch.tensor(example['label'], dtype=torch.long)
        }

class FineTunedModel:
    """Fine-tuned model for better Q&A responses"""
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.model = None
        self.tokenizer = None
        self.logger = logging.getLogger(__name__)
        
        if model_path and os.path.exists(model_path):
            self.load_model()
    
    def load_model(self):
        """Load the fine-tuned model"""
        try:
            self.logger.info(f"Loading fine-tuned model from {self.model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
            self.logger.info("Fine-tuned model loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading fine-tuned model: {e}")
            # Fall back to base model
            self._load_base_model()
    
    def _load_base_model(self):
        """Load base model for fine-tuning"""
        base_model = "microsoft/DialoGPT-small"  # Good for conversational AI
        self.logger.info(f"Loading base model: {base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            base_model, 
            num_labels=2  # Binary classification: good answer vs bad answer
        )
    
    def fine_tune(self, training_data_path: str, output_dir: str, epochs: int = 3):
        """Fine-tune the model on custom data"""
        try:
            self.logger.info("Starting model fine-tuning...")
            
            # Create dataset
            dataset = QADataset(self.tokenizer, training_data_path)
            
            if len(dataset) == 0:
                self.logger.warning("No training data available")
                return False
            
            # Training arguments
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=8,
                per_device_eval_batch_size=8,
                warmup_steps=500,
                weight_decay=0.01,
                logging_dir='./logs',
                logging_steps=10,
                save_steps=500,
                evaluation_strategy="no",
            )
            
            # Create trainer
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=dataset,
                tokenizer=self.tokenizer,
            )
            
            # Train
            trainer.train()
            
            # Save model
            trainer.save_model(output_dir)
            self.tokenizer.save_pretrained(output_dir)
            
            self.logger.info(f"Model fine-tuned and saved to {output_dir}")
            return True
            
        except Exception as e:
            self.logger.error(f"Fine-tuning failed: {e}")
            return False
    
    def predict(self, question: str, candidate_answers: List[str]) -> List[Tuple[str, float]]:
        """Rank candidate answers by relevance to question"""
        if self.model is None:
            return [(answer, 0.5) for answer in candidate_answers]  # Default score
        
        scored_answers = []
        
        for answer in candidate_answers:
            try:
                # Format input
                text = f"Question: {question} Answer: {answer}"
                
                # Tokenize
                inputs = self.tokenizer(
                    text,
                    return_tensors='pt',
                    truncation=True,
                    padding=True,
                    max_length=512
                )
                
                # Predict
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    score = torch.softmax(logits, dim=1)[0][1].item()  # Probability of being good answer
                
                scored_answers.append((answer, score))
                
            except Exception as e:
                self.logger.error(f"Error scoring answer: {e}")
                scored_answers.append((answer, 0.3))  # Default low score
        
        # Sort by score (descending)
        return sorted(scored_answers, key=lambda x: x[1], reverse=True)