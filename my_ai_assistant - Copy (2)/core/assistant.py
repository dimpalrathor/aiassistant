import logging
from typing import Dict, Any
import sys
import os
import json

# Add the parent directory to the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import DataLoader
from utils.preprocessor import DataPreprocessor
from utils.similarity_search import SimilaritySearch
from models.local_model import LocalEmbeddingModel
from core.response_generator import ResponseGenerator
from config.settings import Config

class PersonalAIAssistant:
    def __init__(self, config: Config = None):
        self.config = config or Config()
        self.logger = self._setup_logging()
        
        # Initialize components with config
        self.data_loader = DataLoader(self.config.DATA_FILE)
        self.preprocessor = DataPreprocessor(self.config)
        self.embedding_model = LocalEmbeddingModel(self.config.EMBEDDING_MODEL)
        self.similarity_search = SimilaritySearch(self.embedding_model)
        self.response_generator = ResponseGenerator(self.config)
        
        # State
        self.data_loaded = False
        self.model_ready = False
        self.search_index_ready = False
        
        self.logger.info("Personal AI Assistant instance created")

    def _setup_logging(self):
        """Setup logging configuration"""
        logger = logging.getLogger('PersonalAIAssistant')
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                datefmt='%H:%M:%S'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger

    def initialize(self) -> bool:
        """Initialize the assistant with data and models"""
        try:
            self.logger.info("🚀 Initializing AI Assistant...")
            
            # Load data
            raw_data = self.data_loader.load_data()
            if not self.data_loader.validate_data_structure():
                raise ValueError("Invalid data structure")
            
            self.logger.info("✅ Data loaded successfully")
            
            # Preprocess data
            search_chunks = self.preprocessor.preprocess_data(raw_data)
            if not search_chunks:
                raise ValueError("No searchable chunks created from data")
            
            self.logger.info("✅ Data preprocessing completed")
            
            # Create search index
            self.similarity_search.index_documents(search_chunks)
            self.search_index_ready = True
            
            self.logger.info("✅ Search index created")
            
            # Update state
            self.data_loaded = True
            self.model_ready = True
            
            self.logger.info("🎉 AI Assistant initialized successfully!")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Initialization failed: {e}")
            self.data_loaded = False
            self.model_ready = False
            self.search_index_ready = False
            raise

    def ask_question(self, question: str) -> str:
        """Ask a question and get an answer"""
        if not self.model_ready:
            return "❌ Assistant is not initialized. Please call initialize() first."
        
        if not question or not question.strip():
            return "Please provide a valid question."
        
        try:
            self.logger.info(f"Processing question: '{question}'")
            
            # Get relevant context with increased chunks for better coverage
            context = self.similarity_search.get_relevant_context(
                question, 
                max_chunks=5,
                threshold=self.config.SIMILARITY_THRESHOLD
            )
            
            # Generate answer using fine-tuned model if available
            answer = self.response_generator.generate_answer(question, context)
            
            self.logger.info("Question processed successfully")
            return answer
            
        except Exception as e:
            error_msg = f"I encountered an error while processing your question: {str(e)}"
            self.logger.error(f"Error answering question: {e}")
            return error_msg

    def fine_tune_model(self) -> bool:
        """Fine-tune the model on current data"""
        try:
            self.logger.info("🔄 Starting model fine-tuning...")
            
            # Check if we have training data
            if not os.path.exists(self.config.TRAINING_DATA_PATH):
                self.logger.warning("No training data found. Creating from current data...")
                self._create_training_data()
            
            success = self.response_generator.fine_tune_model(self.config.TRAINING_DATA_PATH)
            
            if success:
                self.logger.info("✅ Model fine-tuning completed successfully!")
            else:
                self.logger.error("❌ Model fine-tuning failed")
            
            return success
            
        except Exception as e:
            self.logger.error(f"❌ Fine-tuning failed: {e}")
            return False

    def _create_training_data(self):
        """Create training data from current Q&A pairs"""
        try:
            qa_pairs = self.data_loader.get_qa_pairs()
            
            if not qa_pairs:
                self.logger.warning("No Q&A pairs found in data for training")
                return
            
            # Create training data file
            os.makedirs(os.path.dirname(self.config.TRAINING_DATA_PATH), exist_ok=True)
            
            with open(self.config.TRAINING_DATA_PATH, 'w', encoding='utf-8') as f:
                for question, answer in qa_pairs:
                    training_example = {
                        "question": question,
                        "answer": answer,
                        "source": "auto_generated"
                    }
                    f.write(json.dumps(training_example, ensure_ascii=False) + '\n')
            
            self.logger.info(f"Created training data with {len(qa_pairs)} examples")
            
        except Exception as e:
            self.logger.error(f"Error creating training data: {e}")

    def get_data_insights(self) -> Dict[str, Any]:
        """Get insights about the loaded data"""
        if not self.data_loaded:
            return {"error": "Data not loaded"}
        
        stats = self.data_loader.get_data_stats()
        index_stats = self.similarity_search.get_index_stats()
        model_info = self.embedding_model.get_model_info()
        
        # Check fine-tuned model status
        fine_tuned_status = "not_available"
        if self.response_generator.fine_tuned_model and self.response_generator.fine_tuned_model.model:
            fine_tuned_status = "loaded"
        
        insights = {
            "data_stats": stats,
            "search_index": index_stats,
            "model_info": model_info,
            "fine_tuned_model": fine_tuned_status,
            "status": "ready" if self.model_ready else "not_ready",
            "components": {
                "data_loaded": self.data_loaded,
                "model_ready": self.model_ready,
                "search_ready": self.search_index_ready,
                "fine_tuned_available": fine_tuned_status == "loaded"
            }
        }
        
        return insights

    def get_raw_data(self):
        """Get the raw loaded data"""
        if not self.data_loaded:
            self.logger.warning("Data not loaded")
            return None
        return self.data_loader.get_raw_data()

    def is_ready(self) -> bool:
        """Check if assistant is ready to use"""
        return self.model_ready and self.data_loaded and self.search_index_ready