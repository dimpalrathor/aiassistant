import json
import os
from typing import Dict, Any, List, Union, Tuple
import logging

class DataLoader:
    def __init__(self, data_file_path: str):
        self.data_file_path = data_file_path
        self.raw_data = None
        self.loaded = False
        self.logger = logging.getLogger(__name__)
        self.file_format = None
        self.qa_pairs = []  # Store detected Q&A pairs
    
    def detect_file_format(self) -> str:
        """Detect if file is JSON or JSONL format"""
        if self.data_file_path.endswith('.jsonl'):
            return 'jsonl'
        elif self.data_file_path.endswith('.json'):
            return 'json'
        else:
            try:
                with open(self.data_file_path, 'r', encoding='utf-8') as file:
                    first_line = file.readline().strip()
                    if first_line:
                        json.loads(first_line)
                        return 'jsonl'
            except:
                pass
            return 'json'
    
    def extract_qa_pairs(self, data: List[Dict]) -> List[Tuple[str, str]]:
        """Extract question-answer pairs from data"""
        qa_pairs = []
        
        for item in data:
            if isinstance(item, dict):
                # Look for question and answer fields
                question = None
                answer = None
                
                for key, value in item.items():
                    if isinstance(value, str):
                        key_lower = key.lower()
                        if any(q_key in key_lower for q_key in ['question', 'query', 'ask']):
                            question = value
                        elif any(a_key in key_lower for a_key in ['answer', 'content', 'explanation', 'description']):
                            answer = value
                
                # If we found both question and answer, add to pairs
                if question and answer:
                    qa_pairs.append((question, answer))
                elif answer:  # If only answer exists, use the first few words as pseudo-question
                    qa_pairs.append((answer[:50] + "...", answer))
        
        self.logger.info(f"Extracted {len(qa_pairs)} Q&A pairs from data")
        return qa_pairs
    
    def load_data(self) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """Load JSON or JSONL data from file"""
        try:
            if not os.path.exists(self.data_file_path):
                raise FileNotFoundError(f"Data file not found: {self.data_file_path}")
            
            self.file_format = self.detect_file_format()
            self.logger.info(f"Loading data from {self.data_file_path} (format: {self.file_format})")
            
            if self.file_format == 'jsonl':
                self.raw_data = self._load_jsonl()
            else:
                self.raw_data = self._load_json()
            
            # Extract Q&A pairs if data is a list
            if isinstance(self.raw_data, list):
                self.qa_pairs = self.extract_qa_pairs(self.raw_data)
            
            self.loaded = True
            self.logger.info(f"Data loaded successfully: {len(self.raw_data) if isinstance(self.raw_data, list) else 'dict'} items")
            return self.raw_data
            
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON format in {self.data_file_path}: {e}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)
        except Exception as e:
            error_msg = f"Error loading data from {self.data_file_path}: {e}"
            self.logger.error(error_msg)
            raise RuntimeError(error_msg)
    
    def _load_json(self) -> Dict[str, Any]:
        """Load regular JSON file"""
        with open(self.data_file_path, 'r', encoding='utf-8') as file:
            return json.load(file)
    
    def _load_jsonl(self) -> List[Dict[str, Any]]:
        """Load JSONL file (each line is a JSON object)"""
        data = []
        line_count = 0
        error_count = 0
        
        with open(self.data_file_path, 'r', encoding='utf-8') as file:
            for line_num, line in enumerate(file, 1):
                line = line.strip()
                if line:
                    line_count += 1
                    try:
                        item = json.loads(line)
                        if isinstance(item, dict):
                            data.append(item)
                        else:
                            self.logger.warning(f"Line {line_num}: Expected JSON object, got {type(item).__name__}")
                            error_count += 1
                    except json.JSONDecodeError as e:
                        self.logger.warning(f"Invalid JSON in line {line_num}: {e}")
                        error_count += 1
        
        if error_count > 0:
            self.logger.warning(f"Encountered {error_count} errors while parsing {line_count} lines")
        
        if not data:
            raise ValueError("No valid JSON data found in file")
        
        self.logger.info(f"Loaded {len(data)} items from JSONL file")
        return data
    
    def validate_data_structure(self) -> bool:
        """Basic validation of data structure"""
        if not self.loaded:
            self.logger.warning("Data not loaded yet")
            return False
        
        if isinstance(self.raw_data, (dict, list)):
            return True
        
        self.logger.warning(f"Unexpected data type: {type(self.raw_data)}")
        return False
    
    def get_data_stats(self) -> Dict[str, Any]:
        """Get statistics about the loaded data"""
        if not self.loaded:
            self.logger.warning("No data loaded for statistics")
            return {}
        
        stats = {
            "file_format": self.file_format,
            "data_type": type(self.raw_data).__name__,
            "total_items": 0,
            "qa_pairs": len(self.qa_pairs),
            "structure": "unknown",
            "size_bytes": os.path.getsize(self.data_file_path) if os.path.exists(self.data_file_path) else 0
        }
        
        if isinstance(self.raw_data, dict):
            stats["total_items"] = len(self.raw_data)
            stats["structure"] = "dictionary"
            stats["keys"] = list(self.raw_data.keys())
        elif isinstance(self.raw_data, list):
            stats["total_items"] = len(self.raw_data)
            stats["structure"] = "list"
            if self.raw_data:
                sample_item = self.raw_data[0]
                if isinstance(sample_item, dict):
                    stats["sample_keys"] = list(sample_item.keys())
        
        self.logger.info(f"Data stats: {stats}")
        return stats
    
    def get_raw_data(self):
        """Get the raw loaded data"""
        if not self.loaded:
            self.logger.warning("Data not loaded")
            return None
        return self.raw_data
    
    def get_qa_pairs(self) -> List[Tuple[str, str]]:
        """Get extracted Q&A pairs"""
        return self.qa_pairs