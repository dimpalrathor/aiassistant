from typing import List, Tuple, Any, Dict
import re
import logging

class DataPreprocessor:
    def __init__(self, config: Any = None):
        self.logger = logging.getLogger(__name__)
        self.config = config
    
    @staticmethod
    def flatten_json_data(data: Any, current_path: str = "") -> List[Tuple[str, Any]]:
        """Convert nested JSON structure into flat list of (path, value) pairs"""
        flattened = []
        
        if isinstance(data, dict):
            for key, value in data.items():
                new_path = f"{current_path}.{key}" if current_path else key
                flattened.extend(DataPreprocessor.flatten_json_data(value, new_path))
        
        elif isinstance(data, list):
            for i, item in enumerate(data):
                new_path = f"{current_path}[{i}]" if current_path else f"[{i}]"
                flattened.extend(DataPreprocessor.flatten_json_data(item, new_path))
        
        else:
            cleaned_value = DataPreprocessor.clean_value(str(data))
            if cleaned_value:
                flattened.append((current_path, cleaned_value))
        
        return flattened
    
    @staticmethod
    def clean_value(value: str) -> str:
        """Clean and normalize string values"""
        if value is None:
            return ""
        
        value = re.sub(r'\s+', ' ', value.strip())
        value = re.sub(r'[.!?]{2,}', '.', value)
        
        return value
    
    def create_searchable_chunks(self, flattened_data: List[Tuple[str, Any]]) -> List[str]:
        """Create searchable text chunks with Q&A prioritization"""
        chunks = []
        answer_chunks = []
        question_chunks = []
        other_chunks = []
        
        for path, value in flattened_data:
            if not value or len(value) < 3:
                continue
            
            # Skip very long values that might be noise
            if len(value) > 1000:
                continue
            
            chunk = f"{path}: {value}" if path else value
            
            # Categorize chunks
            if path and any(keyword in path.lower() for keyword in self.config.ANSWER_KEYWORDS):
                answer_chunks.append(chunk)
            elif path and any(keyword in path.lower() for keyword in self.config.QUESTION_KEYWORDS):
                question_chunks.append(chunk)
            else:
                other_chunks.append(chunk)
        
        # Prioritize answers if configured
        if self.config.PRIORITIZE_ANSWERS:
            chunks.extend(answer_chunks)
            chunks.extend(other_chunks)
            chunks.extend(question_chunks)
        else:
            chunks.extend(answer_chunks)
            chunks.extend(question_chunks)
            chunks.extend(other_chunks)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_chunks = []
        for chunk in chunks:
            if chunk not in seen:
                seen.add(chunk)
                unique_chunks.append(chunk)
        
        return unique_chunks
    
    def preprocess_data(self, raw_data: Any) -> List[str]:
        """Complete preprocessing pipeline with Q&A optimization"""
        self.logger.info("Starting data preprocessing with Q&A optimization")
        
        if isinstance(raw_data, list):
            all_chunks = []
            for i, item in enumerate(raw_data):
                if isinstance(item, dict):
                    # Add metadata context
                    item_type = item.get('type', 'item')
                    topic = item.get('topic', '')
                    category = item.get('category', '')
                    
                    context_parts = [f"[{item_type}"]
                    if topic:
                        context_parts.append(f"topic:{topic}")
                    if category:
                        context_parts.append(f"category:{category}")
                    context_parts.append(f"id:{i}]")
                    
                    context = " ".join(context_parts)
                    
                    flattened = self.flatten_json_data(item)
                    chunks = self.create_searchable_chunks(flattened)
                    
                    # Add context to chunks
                    contextual_chunks = []
                    for chunk in chunks:
                        contextual_chunks.append(f"{context} {chunk}")
                    
                    all_chunks.extend(contextual_chunks)
                else:
                    all_chunks.append(f"item_{i}: {str(item)}")
            
            self.logger.info(f"Processed {len(raw_data)} items into {len(all_chunks)} chunks")
            return all_chunks
        
        elif isinstance(raw_data, dict):
            flattened = self.flatten_json_data(raw_data)
            chunks = self.create_searchable_chunks(flattened)
            self.logger.info(f"Processed single dict into {len(chunks)} chunks")
            return chunks
        
        else:
            chunks = [f"data: {str(raw_data)}"]
            self.logger.info(f"Processed single value into {len(chunks)} chunks")
            return chunks