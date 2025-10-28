import argparse
import sys
import os
import logging

# Add the parent directory to the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.assistant import PersonalAIAssistant
from config.settings import Config

def setup_logging():
    """Setup basic logging for CLI"""
    logging.basicConfig(
        level=logging.WARNING,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )

def print_banner():
    """Print welcome banner"""
    banner = """
    🤖 Personal AI Assistant (Fine-tuned)
    -------------------------------------
    Your smart companion for 
    analyzing personal data
    With fine-tuning capabilities
    -------------------------------------
    """
    print(banner)

def main():
    setup_logging()
    
    parser = argparse.ArgumentParser(description='Personal AI Assistant - CLI Interface')
    parser.add_argument('--data', '-d', help='Path to JSON/JSONL data file')
    parser.add_argument('--question', '-q', help='Direct question to ask')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    parser.add_argument('--train', '-t', action='store_true', help='Fine-tune model on data')
    
    args = parser.parse_args()
    
    # Update config if data file provided
    config = Config()
    if args.data:
        if not os.path.exists(args.data):
            print(f"❌ Data file not found: {args.data}")
            sys.exit(1)
        config.DATA_FILE = args.data
    
    # Initialize assistant
    assistant = PersonalAIAssistant(config)
    
    try:
        print("🔄 Initializing AI Assistant...")
        assistant.initialize()
        
        # Fine-tune if requested
        if args.train:
            print("🔄 Fine-tuning model on your data...")
            success = assistant.fine_tune_model()
            if success:
                print("✅ Model fine-tuning completed!")
            else:
                print("❌ Model fine-tuning failed")
            return
        
        # Show data insights
        insights = assistant.get_data_insights()
        print("✅ Assistant Ready!")
        print(f"📊 Loaded {insights['data_stats']['total_items']} data items")
        print(f"📁 File format: {insights['data_stats'].get('file_format', 'unknown')}")
        print(f"🔍 {insights['search_index']['document_count']} searchable chunks")
        print(f"🤖 Fine-tuned model: {insights['fine_tuned_model']}")
        print("\n💬 Type your questions below (type 'quit' to exit)")
        print("   Type 'help' for available commands\n")
        
        # Direct question mode
        if args.question:
            answer = assistant.ask_question(args.question)
            print(f"\nQ: {args.question}")
            print(f"A: {answer}")
            return
        
        # Interactive mode
        while True:
            try:
                question = input("\nYou: ").strip()
                
                if question.lower() in ['quit', 'exit', 'bye']:
                    print("\n👋 Goodbye!")
                    break
                elif question.lower() in ['help', '?']:
                    print("\n📚 Available commands:")
                    print("  - 'insights' - Show detailed data insights")
                    print("  - 'status' - Check assistant status")
                    print("  - 'train' - Fine-tune the model")
                    print("  - 'model_status' - Check model status")
                    print("  - 'clear' - Clear conversation history")
                    print("  - 'quit' - Exit the assistant")
                    print("  - 'help' - Show this help message")
                elif question.lower() == 'insights':
                    insights = assistant.get_data_insights()
                    print("\n📈 Data Insights:")
                    print(f"  File Format: {insights['data_stats'].get('file_format', 'N/A')}")
                    print(f"  Data Type: {insights['data_stats']['data_type']}")
                    print(f"  Total Items: {insights['data_stats']['total_items']}")
                    print(f"  Q&A Pairs: {insights['data_stats'].get('qa_pairs', 0)}")
                    print(f"  Search Chunks: {insights['search_index']['document_count']}")
                    print(f"  Fine-tuned Model: {insights['fine_tuned_model']}")
                elif question.lower() == 'status':
                    status = "✅ Ready" if assistant.is_ready() else "❌ Not Ready"
                    print(f"\n🔧 Assistant Status: {status}")
                elif question.lower() == 'train':
                    print("🔄 Fine-tuning model... This may take a few minutes.")
                    success = assistant.fine_tune_model()
                    if success:
                        print("✅ Model fine-tuning completed successfully!")
                    else:
                        print("❌ Model fine-tuning failed")
                elif question.lower() == 'model_status':
                    insights = assistant.get_data_insights()
                    print(f"\n🤖 Model Status:")
                    print(f"  Base Model: {insights['model_info']['model_name']}")
                    print(f"  Fine-tuned: {insights['fine_tuned_model']}")
                    print(f"  Embedding Dimension: {insights['model_info'].get('embedding_dimension', 'N/A')}")
                elif question.lower() == 'clear':
                    assistant.response_generator.clear_history()
                    print("\n🧹 Conversation history cleared")
                elif question:
                    answer = assistant.ask_question(question)
                    print(f"\nAssistant: {answer}")
                else:
                    print("Please enter a question or command.")
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
    
    except Exception as e:
        print(f"❌ Failed to initialize assistant: {e}")
        sys.exit(1)

if __name__ == "__main__":
    print_banner()
    main()