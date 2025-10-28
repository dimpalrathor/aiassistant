import unittest
import os
import json
import tempfile
import sys

# Add the parent directory to the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.assistant import PersonalAIAssistant
from config.settings import Config

class TestAssistant(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures"""
        self.test_data = [
            {"name": "Test User", "email": "test@example.com"},
            {"note": "Meeting notes", "content": "Discuss project requirements"}
        ]
        
        # Create temporary JSONL file
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False)
        for item in self.test_data:
            self.temp_file.write(json.dumps(item) + '\n')
        self.temp_file.close()
        
        # Create custom config
        self.config = Config()
        self.config.DATA_FILE = self.temp_file.name
    
    def tearDown(self):
        """Clean up after tests"""
        os.unlink(self.temp_file.name)
    
    def test_assistant_initialization_with_jsonl(self):
        """Test assistant initialization with JSONL"""
        assistant = PersonalAIAssistant(self.config)
        success = assistant.initialize()
        
        self.assertTrue(success)
        self.assertTrue(assistant.is_ready())
    
    def test_ask_question_with_jsonl(self):
        """Test asking questions with JSONL data"""
        assistant = PersonalAIAssistant(self.config)
        assistant.initialize()
        
        response = assistant.ask_question("test")
        
        self.assertIsInstance(response, str)
        self.assertNotEqual(response, "")
        self.assertNotIn("❌", response)  # Should not be an error
    
    def test_get_insights_with_jsonl(self):
        """Test getting data insights with JSONL"""
        assistant = PersonalAIAssistant(self.config)
        assistant.initialize()
        
        insights = assistant.get_data_insights()
        
        self.assertIn('data_stats', insights)
        self.assertIn('search_index', insights)
        self.assertIn('model_info', insights)
        self.assertEqual(insights['status'], 'ready')
        self.assertEqual(insights['data_stats']['file_format'], 'jsonl')

if __name__ == '__main__':
    unittest.main()