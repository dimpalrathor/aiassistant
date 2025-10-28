import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import logging
import os
from typing import List, Dict, Any

class LocalEmbeddingModel:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.logger = logging.getLogger(__name__)
        self._ensure_model_loaded()
    
    def _ensure_model_loaded(self):
        """Ensure the model is loaded"""
        if self.model is None:
            self.load_model()
    
    def load_model(self):
        """Load the sentence transformer model"""
        try:
            self.logger.info(f"Loading model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.logger.info(f"Model {self.model_name} loaded successfully")
        except Exception as e:
            self.logger.error(f"Error loading model {self.model_name}: {e}")
            raise
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """Convert list of texts to embeddings"""
        self._ensure_model_loaded()
        
        if not texts:
            self.logger.warning("Empty text list provided for encoding")
            return np.array([])
        
        self.logger.info(f"Encoding {len(texts)} texts")
        try:
            embeddings = self.model.encode(texts, show_progress_bar=False)
            self.logger.info("Text encoding completed")
            return embeddings
        except Exception as e:
            self.logger.error(f"Error encoding texts: {e}")
            raise
    
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query"""
        self._ensure_model_loaded()
        
        if not query or not query.strip():
            self.logger.warning("Empty query provided for encoding")
            return np.array([])
        
        try:
            return self.model.encode([query])
        except Exception as e:
            self.logger.error(f"Error encoding query: {e}")
            raise
    
    def calculate_similarity(self, query_embedding: np.ndarray, document_embeddings: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity between query and documents"""
        if query_embedding.size == 0 or document_embeddings.size == 0:
            self.logger.warning("Empty embeddings provided for similarity calculation")
            return np.array([])
        
        try:
            similarities = cosine_similarity(query_embedding, document_embeddings)[0]
            return similarities
        except Exception as e:
            self.logger.error(f"Error calculating similarities: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if self.model is None:
            return {"status": "not_loaded"}
        
        return {
            "status": "loaded",
            "model_name": self.model_name,
            "embedding_dimension": self.model.get_sentence_embedding_dimension()
        }