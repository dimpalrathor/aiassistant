"""
Configuration settings for the Personal AI Assistant with Fine-tuning
"""

class Config:
    # Model settings
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    SIMILARITY_THRESHOLD = 0.3
    TOP_K_RESULTS = 5
    MAX_CONTEXT_LENGTH = 1000
    
    # File paths
    DATA_FILE = "data/personal_data.jsonl"
    MODEL_CACHE = "models/cache/"
    FINE_TUNED_MODEL_PATH = "models/fine_tuned_model"
    TRAINING_DATA_PATH = "data/training_data.jsonl"
    
    # Response settings
    ENABLE_SMART_RESPONSES = True
    USE_FINE_TUNED_MODEL = True  # Toggle fine-tuning on/off
    
    RESPONSE_TEMPLATES = {
        "greeting": [
            "Hello! I'm your personal AI assistant. How can I help you today?",
            "Hi there! Ready to explore your data together?",
            "Greetings! I'm here to help you analyze your personal data."
        ],
        "no_data": "I don't have enough relevant information in my database to answer that question. Could you try rephrasing or asking something else?",
        "suggestions": "Would you like me to search for something more specific?",
        "help": """
Available commands:
- 'insights' - Show data insights
- 'quit' or 'exit' - End the conversation
- 'help' - Show this help message
- 'train' - Fine-tune the model on your data
- 'model_status' - Check model status

You can ask me questions like:
- What information do you have about [topic]?
- Tell me about [specific data point]
- Show me my [category] data
- Analyze my [data type]
""",
        "qa_found": "Based on my knowledge base:",
        "multiple_matches": "I found several relevant pieces of information:"
    }
    
    # Search settings
    MAX_SEARCH_RESULTS = 5
    MIN_SIMILARITY_SCORE = 0.2
    
    # Q&A specific settings
    ANSWER_KEYWORDS = ['answer', 'content', 'explanation', 'description', 'solution', 'response']
    QUESTION_KEYWORDS = ['question', 'query', 'ask']
    PRIORITIZE_ANSWERS = True
    
    # Fine-tuning settings
    FINE_TUNE_EPOCHS = 3
    FINE_TUNE_BATCH_SIZE = 8
    FINE_TUNE_LEARNING_RATE = 2e-5
    FINE_TUNE_MAX_LENGTH = 512