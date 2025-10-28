#!/usr/bin/env python3
"""
Personal AI Assistant - Main Entry Point

A smart assistant that analyzes your personal JSON/JSONL data
and answers questions intelligently without any API calls.
"""

import argparse
import sys
import os

def main():
    # Set the port for Render
    port = int(os.environ.get("PORT", 10000))
    
    # Run Streamlit app
    os.system(f"streamlit run interface/web_ui.py --server.port {port} --server.address 0.0.0.0")
def main():
    parser = argparse.ArgumentParser(
        description='Personal AI Assistant - Analyze your personal data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Interactive CLI mode
  python main.py --web                    # Start web interface
  python main.py --question "What data do you have?"
  python main.py --data my_data.jsonl     # Use custom data file
        """
    )
    
    parser.add_argument('--web', action='store_true', help='Start web interface')
    parser.add_argument('--data', '-d', help='Path to JSON/JSONL data file')
    parser.add_argument('--question', '-q', help='Direct question to ask')
    parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    if args.web:
        # Start web interface
        try:
            from interface.web_ui import main as web_main
            web_main()
        except ImportError as e:
            print("❌ Streamlit not installed. Please install with: pip install streamlit")
            sys.exit(1)
    else:
        # Start CLI interface
        from interface.cli import main as cli_main
        
        # Pass arguments to CLI
        if args.data or args.question or args.verbose:
            # Build command line arguments for CLI
            cli_args = []
            if args.data:
                cli_args.extend(['--data', args.data])
            if args.question:
                cli_args.extend(['--question', args.question])
            if args.verbose:
                cli_args.append('--verbose')
            
            # Set sys.argv for the CLI
            sys.argv = [sys.argv[0]] + cli_args
        
        cli_main()

if __name__ == "__main__":
    main()