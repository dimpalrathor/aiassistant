import unittest
import os
import json
import tempfile
import sys

# Add the parent directory to the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import DataLoader

class TestDataLoading(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_data = [
            {"name": "Test User", "age": 30},
            {"name": "Test User 2", "age": 25}
        ]
        
        # Create temporary JSONL file
        self.temp_jsonl_file = tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False)
        for item in self.test_data:
            self.temp_jsonl_file.write(json.dumps(item) + '\n')
        self.temp_jsonl_file.close()
    
    def tearDown(self):
        """Clean up after tests"""
        os.unlink(self.temp_jsonl_file.name)
    
    def test_load_jsonl(self):
        """Test loading JSONL data"""
        loader = DataLoader(self.temp_jsonl_file.name)
        data = loader.load_data()
        
        self.assertIsNotNone(data)
        self.assertEqual(len(data), 2)
        self.assertTrue(loader.loaded)
        self.assertEqual(loader.file_format, 'jsonl')
    
    def test_validate_jsonl_structure(self):
        """Test JSONL data structure validation"""
        loader = DataLoader(self.temp_jsonl_file.name)
        loader.load_data()
        
        self.assertTrue(loader.validate_data_structure())
    
    def test_get_jsonl_stats(self):
        """Test getting JSONL data statistics"""
        loader = DataLoader(self.temp_jsonl_file.name)
        loader.load_data()
        stats = loader.get_data_stats()
        
        self.assertEqual(stats['file_format'], 'jsonl')
        self.assertEqual(stats['data_type'], 'list')
        self.assertEqual(stats['total_items'], 2)

if __name__ == '__main__':
    unittest.main()