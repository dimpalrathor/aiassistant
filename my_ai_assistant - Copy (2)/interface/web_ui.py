import streamlit as st
import os
import sys
import logging
import base64
from io import BytesIO
import tempfile
import pyttsx3
import speech_recognition as sr
from pydub import AudioSegment

# Add the parent directory to the path to allow imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.assistant import PersonalAIAssistant
from config.settings import Config

# Configure logging
logging.basicConfig(level=logging.INFO)

def initialize_assistant():
    """Initialize the AI assistant with default data file"""
    config = Config()
    # Use the default data file from config (data/personal_data.jsonl)
    assistant = PersonalAIAssistant(config)
    assistant.initialize()
    return assistant

def autoplay_audio(audio_bytes):
    """Auto-play audio in Streamlit"""
    b64 = base64.b64encode(audio_bytes).decode()
    md = f"""
    <audio controls autoplay="true">
    <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
    </audio>
    """
    st.markdown(md, unsafe_allow_html=True)

def text_to_speech(text):
    """Convert text to speech using pyttsx3 (offline)"""
    try:
        engine = pyttsx3.init()
        
        # Configure voice properties
        engine.setProperty('rate', 150)    # Speed percent
        engine.setProperty('volume', 0.9)  # Volume 0-1
        
        # Get available voices and select a good one
        voices = engine.getProperty('voices')
        if len(voices) > 1:
            # Prefer female voice if available
            for voice in voices:
                if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                    engine.setProperty('voice', voice.id)
                    break
            else:
                engine.setProperty('voice', voices[1].id)  # Use second voice if available
        
        # Save to bytes buffer
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as f:
            temp_path = f.name
        
        engine.save_to_file(text, temp_path)
        engine.runAndWait()
        
        with open(temp_path, 'rb') as f:
            audio_bytes = f.read()
        
        # Clean up
        os.unlink(temp_path)
        return audio_bytes
        
    except Exception as e:
        st.error(f"Text-to-speech error: {e}")
        return None

def speech_to_text(audio_data):
    """Convert speech to text using SpeechRecognition"""
    try:
        r = sr.Recognizer()
        
        # Convert audio data to AudioFile format
        audio_segment = AudioSegment.from_file(BytesIO(audio_data))
        
        # Export as WAV
        wav_buffer = BytesIO()
        audio_segment.export(wav_buffer, format="wav")
        wav_buffer.seek(0)
        
        with sr.AudioFile(wav_buffer) as source:
            # Adjust for ambient noise and record
            r.adjust_for_ambient_noise(source, duration=0.5)
            audio = r.record(source)
            text = r.recognize_google(audio)
            return text
            
    except sr.UnknownValueError:
        return None  # Return None instead of error message for cleaner handling
    except sr.RequestError as e:
        st.error(f"Speech recognition service error: {e}")
        return None
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None

def main():
    st.set_page_config(
        page_title="My Personal AI Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="collapsed"  # No sidebar
    )
    
    # Hide the sidebar completely
    st.markdown("""
    <style>
    /* Hide the sidebar */
    .css-1d391kg {display: none}
    /* Main content area full width */
    .main .block-container {padding-top: 2rem;}
    </style>
    """, unsafe_allow_html=True)
    
    # Custom CSS for modern chat interface
    st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .assistant-response {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
        border-left: 4px solid #1f77b4;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .user-question {
        background-color: #e6f3ff;
        padding: 1.5rem;
        border-radius: 1rem;
        margin: 1rem 0;
        border-left: 4px solid #ff6b6b;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .status-ready {
        background-color: #d4edda;
        color: #155724;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
        text-align: center;
        margin: 1rem 0;
    }
    .voice-button {
        background-color: #ff6b6b;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 0.5rem;
        cursor: pointer;
        margin: 0.5rem;
    }
    .chat-container {
        max-height: 60vh;
        overflow-y: auto;
        padding: 1rem;
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        background-color: #fafafa;
    }
    .voice-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
    }
    .control-section {
        background-color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stAudio {
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Header
    st.markdown('<h1 class="main-header">🤖 My Personal AI Assistant</h1>', unsafe_allow_html=True)
    
    # Initialize session state
    if 'assistant' not in st.session_state:
        st.session_state.assistant = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'last_question' not in st.session_state:
        st.session_state.last_question = ""
    if 'process_voice' not in st.session_state:
        st.session_state.process_voice = False
    if 'auto_play_audio' not in st.session_state:
        st.session_state.auto_play_audio = True
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    
    # Auto-initialize assistant on first load
    if not st.session_state.initialized:
        with st.spinner("🚀 Initializing AI Assistant..."):
            try:
                st.session_state.assistant = initialize_assistant()
                st.session_state.initialized = True
                st.success("✅ Assistant initialized successfully!")
            except Exception as e:
                st.error(f"❌ Failed to initialize assistant: {e}")
                st.info("Please make sure your data file is located at: data/personal_data.jsonl")
    
    # Main layout - two columns for chat and voice controls
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Assistant status
        if st.session_state.assistant:
            insights = st.session_state.assistant.get_data_insights()
            st.markdown(f'''
            <div class="status-ready">
                ✅ Assistant Ready | Data Items: {insights['data_stats']['total_items']} | 
                Search Chunks: {insights['search_index']['document_count']}
            </div>
            ''', unsafe_allow_html=True)
        
        # Chat container
        if st.session_state.chat_history:
            st.markdown("### 💬 Conversation")
        else:
            st.markdown("### 💬 Start chatting with your AI Assistant")
            
        st.markdown('<div class="chat-container">', unsafe_allow_html=True)
        
        # Display chat history
        for i, message in enumerate(st.session_state.chat_history):
            if message['role'] == 'user':
                st.markdown(f'<div class="user-question"><strong>You:</strong> {message["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="assistant-response"><strong>Assistant:</strong> {message["content"]}</div>', unsafe_allow_html=True)
                
                # Add voice playback for assistant responses
                if st.button("🔊 Play Audio", key=f"play_{i}", use_container_width=True):
                    audio_bytes = text_to_speech(message['content'])
                    if audio_bytes:
                        autoplay_audio(audio_bytes)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="control-section">', unsafe_allow_html=True)
        st.write("### ⚙️ Controls")
        
        # Auto-play setting
        st.session_state.auto_play_audio = st.checkbox(
            "Auto-play responses", 
            value=st.session_state.auto_play_audio,
            help="Automatically play audio for assistant responses"
        )
        
        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
        
        # Reinitialize button
        if st.button("🔄 Reinitialize", use_container_width=True):
            with st.spinner("Reinitializing..."):
                try:
                    st.session_state.assistant = initialize_assistant()
                    st.session_state.chat_history = []
                    st.success("Assistant reinitialized!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Reinitialization failed: {e}")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="voice-section">', unsafe_allow_html=True)
        st.write("### 🎤 Voice Input")
        
        # Voice recording
        audio_data = st.audio_input("Speak your question...", key="voice_input")
        
        if audio_data:
            # Process audio input
            with st.spinner("🎤 Processing voice..."):
                question = speech_to_text(audio_data)
                if question:
                    st.success(f"**Recognized:** {question}")
                    # Store the question and trigger processing
                    st.session_state.last_question = question
                    st.session_state.process_voice = True
                else:
                    st.error("Could not understand audio. Please try again.")
        
        # Voice status
        if st.session_state.assistant:
            st.success("✅ Voice ready")
        else:
            st.warning("⚠️ Assistant not ready")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Process voice input if available
    if st.session_state.get('process_voice', False) and st.session_state.last_question:
        question = st.session_state.last_question
        st.session_state.chat_history.append({'role': 'user', 'content': question})
        
        # Get assistant response
        if st.session_state.assistant:
            with st.spinner("🤔 Thinking..."):
                try:
                    response = st.session_state.assistant.ask_question(question)
                    st.session_state.chat_history.append({'role': 'assistant', 'content': response})
                    
                    # Auto-play assistant response if enabled
                    if st.session_state.auto_play_audio:
                        audio_response = text_to_speech(response)
                        if audio_response:
                            autoplay_audio(audio_response)
                            st.success("🔊 Playing response...")
                    
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.session_state.chat_history.append({'role': 'assistant', 'content': error_msg})
        else:
            st.session_state.chat_history.append({
                'role': 'assistant', 
                'content': "Assistant is not ready. Please try reinitializing."
            })
        
        # Reset voice processing flags
        st.session_state.process_voice = False
        st.session_state.last_question = ""
        st.rerun()
    
    # Text input at bottom (full width)
    st.markdown("---")
    
    # Use a form to handle text input properly
    with st.form(key="chat_form", clear_on_submit=True):
        col1, col2 = st.columns([4, 1])
        
        with col1:
            user_input = st.text_input(
                "Type your question here...", 
                key="text_input",
                placeholder="Ask anything about your data or use voice input above...",
                label_visibility="collapsed"
            )
        
        with col2:
            submit_button = st.form_submit_button("🚀 Send", use_container_width=True)
    
    # Handle form submission
    if submit_button and user_input.strip():
        # Add user message to chat history
        st.session_state.chat_history.append({'role': 'user', 'content': user_input})
        
        # Get assistant response
        if st.session_state.assistant:
            with st.spinner("🤔 Thinking..."):
                try:
                    response = st.session_state.assistant.ask_question(user_input)
                    st.session_state.chat_history.append({'role': 'assistant', 'content': response})
                    
                    # Auto-play assistant response if enabled
                    if st.session_state.auto_play_audio:
                        audio_response = text_to_speech(response)
                        if audio_response:
                            autoplay_audio(audio_response)
                            
                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.session_state.chat_history.append({'role': 'assistant', 'content': error_msg})
        else:
            st.session_state.chat_history.append({
                'role': 'assistant', 
                'content': "Assistant is not ready. Please try reinitializing."
            })
        
        st.rerun()

    # Footer information
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "🤖 Personal AI Assistant | Your data remains private and local"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()