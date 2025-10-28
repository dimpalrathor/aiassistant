import numpy as np
from typing import List, Tuple, Dict, Any
import logging
from models.local_model import LocalEmbeddingModel

class SimilaritySearch:
    def __init__(self, embedding_model: LocalEmbeddingModel):
        self.embedding_model = embedding_model
        self.document_embeddings = None
        self.documents = None
        self.logger = logging.getLogger(__name__)
    
    def index_documents(self, documents: List[str]):
        """Create search index for documents"""
        if not documents:
            self.logger.warning("No documents provided for indexing")
            return
        
        self.logger.info(f"Indexing {len(documents)} documents")
        self.documents = documents
        self.document_embeddings = self.embedding_model.encode_texts(documents)
        self.logger.info("Document indexing completed")
    
    def search(self, query: str, top_k: int = 5, threshold: float = 0.3) -> List[Tuple[str, float]]:
        """Search for similar documents"""
        if self.document_embeddings is None:
            self.logger.error("No documents indexed. Call index_documents first.")
            raise ValueError("No documents indexed. Call index_documents first.")
        
        if not query or not query.strip():
            self.logger.warning("Empty query received")
            return []
        
        self.logger.info(f"Searching for: '{query}'")
        
        try:
            # Encode query
            query_embedding = self.embedding_model.encode_query(query)
            
            # Calculate similarities
            similarities = self.embedding_model.calculate_similarity(
                query_embedding, 
                self.document_embeddings
            )
            
            # Get top results
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            results = []
            
            for idx in top_indices:
                score = float(similarities[idx])
                if score > threshold:
                    results.append((self.documents[idx], score))
            
            self.logger.info(f"Found {len(results)} relevant results")
            return results
            
        except Exception as e:
            self.logger.error(f"Error during search: {e}")
            return []
    
    def get_relevant_context(self, query: str, max_chunks: int = 3, threshold: float = 0.3) -> str:
        """Get relevant context for answering questions"""
        results = self.search(query, top_k=max_chunks * 2, threshold=threshold)
        
        if not results:
            self.logger.info("No relevant context found for query")
            return ""
        
        # Use top results as context, sorted by relevance
        sorted_results = sorted(results, key=lambda x: x[1], reverse=True)
        context_chunks = [doc for doc, score in sorted_results[:max_chunks]]
        
        context = "\n".join(context_chunks)
        self.logger.info(f"Created context with {len(context_chunks)} chunks")
        
        return context
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the search index"""
        if self.documents is None:
            return {"status": "not_indexed"}
        
        return {
            "status": "indexed",
            "document_count": len(self.documents),
            "embedding_shape": self.document_embeddings.shape if self.document_embeddings is not None else None
        }