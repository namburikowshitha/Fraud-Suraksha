import streamlit as st
import warnings
import dotenv
import os
import time
import shutil
import hashlib
import speech_recognition as sr
import pyttsx3
import threading
import queue
import numpy as np
import tempfile
import wave
import json
from pathlib import Path
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# Suppress warnings
warnings.filterwarnings('ignore')

# Load environment variables
dotenv.load_dotenv()
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
GOOGLE_SPEECH_API_KEY = os.getenv('GOOGLE_SPEECH_API_KEY')
AZURE_SPEECH_KEY = os.getenv('AZURE_SPEECH_KEY')
AZURE_SPEECH_REGION = os.getenv('AZURE_SPEECH_REGION')
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')

# Initialize speech recognition and text-to-speech engines
recognizer = sr.Recognizer()
engine = pyttsx3.init()

# Configure voice settings for a deep voice
engine.setProperty('rate', 150)  # Slower rate for more natural speech
engine.setProperty('volume', 0.9)  # Slightly lower volume for better clarity
voices = engine.getProperty('voices')
# Set to a male voice if available
for voice in voices:
    if "male" in voice.name.lower():
        engine.setProperty('voice', voice.id)
        break

# Add speech engine lock and queue
speech_lock = threading.Lock()
speech_queue = queue.Queue()
is_speaking = False

def speech_worker():
    """Background worker to handle speech synthesis"""
    global is_speaking
    while True:
        try:
            text = speech_queue.get()
            if text is None:  # Poison pill to stop the worker
                break
            with speech_lock:
                is_speaking = True
                engine.say(text)
                engine.runAndWait()
                is_speaking = False
        except Exception as e:
            st.error(f"Error in speech worker: {str(e)}")
            is_speaking = False
        finally:
            speech_queue.task_done()

# Start speech worker thread
speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

def speak_text(text, use_deep_voice=True):
    """Convert text to speech using pyttsx3 with thread safety"""
    try:
        # Configure voice settings
        with speech_lock:
            engine.setProperty('rate', st.session_state.voice_settings["rate"])
            engine.setProperty('volume', st.session_state.voice_settings["volume"])
            
            # Set voice type (deep or natural)
            voices = engine.getProperty('voices')
            if use_deep_voice:
                # Try to find a male voice for deep voice
                for voice in voices:
                    if "male" in voice.name.lower():
                        engine.setProperty('voice', voice.id)
                        break
            else:
                # Use the first available voice for natural voice
                if voices:
                    engine.setProperty('voice', voices[0].id)
        
        # Add text to speech queue
        speech_queue.put(text)
        
    except Exception as e:
        st.error(f"Error in text-to-speech: {str(e)}")

def start_recording():
    """Start recording in a separate thread with improved feedback"""
    try:
        # Test microphone access
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
        st.session_state.is_recording = True
        speak_text("I'm listening to you. Please speak now.", use_deep_voice=True)
        threading.Thread(target=record_audio, daemon=True).start()
    except Exception as e:
        st.error(f"Error accessing microphone: {str(e)}")
        speak_text("I couldn't access the microphone. Please check your settings.", use_deep_voice=True)

def record_audio():
    """Record audio and convert to text with improved error handling"""
    try:
        with sr.Microphone() as source:
            # Adjust for ambient noise
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            st.session_state.audio_queue.put("🎤 Listening... Speak now!")
            
            # Record audio with visual feedback
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            
            # Save audio to temporary file for offline processing
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_audio:
                with wave.open(temp_audio.name, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(16000)
                    wf.writeframes(audio.get_wav_data())
            
            # Process the audio using Vosk
            text = ""
            model = load_vosk_model()
            if model:
                from vosk import KaldiRecognizer
                wf = wave.open(temp_audio.name, "rb")
                rec = KaldiRecognizer(model, wf.getframerate())
                rec.SetWords(True)
                while True:
                    data = wf.readframes(4000)
                    if len(data) == 0:
                        break
                    if rec.AcceptWaveform(data):
                        result = json.loads(rec.Result())
                        text += result.get("text", "")
                result = json.loads(rec.FinalResult())
                text += result.get("text", "")
                wf.close()
            
            # Clean up temporary file
            os.unlink(temp_audio.name)
            
            if text:
                st.session_state.voice_text = text
                st.session_state.audio_queue.put("✅ Voice input received!")
                st.session_state.is_recording = False
                speak_text(f"I heard you say: {text}", use_deep_voice=True)
            else:
                raise Exception("No text was recognized")
            
    except sr.WaitTimeoutError:
        st.session_state.audio_queue.put("⏰ No speech detected within timeout")
        st.session_state.is_recording = False
        speak_text("I didn't hear anything. Please try again.", use_deep_voice=True)
    except sr.UnknownValueError:
        st.session_state.audio_queue.put("❌ Could not understand audio")
        st.session_state.is_recording = False
        speak_text("I couldn't understand that. Please try again.", use_deep_voice=True)
    except sr.RequestError as e:
        st.session_state.audio_queue.put(f"🌐 Could not request results; {str(e)}")
        st.session_state.is_recording = False
        speak_text("I'm having trouble connecting to the speech service. Please try again.", use_deep_voice=True)
    except Exception as e:
        st.session_state.audio_queue.put(f"⚠️ Error in voice recognition: {str(e)}")
        st.session_state.is_recording = False
        speak_text("I encountered an error. Please try again.", use_deep_voice=True)

# Initialize Whisper model
@st.cache_resource
def load_whisper_model():
    try:
        return whisper.load_model("base")
    except Exception as e:
        st.error(f"Error loading Whisper model: {str(e)}")
        return None

# Initialize Vosk model
@st.cache_resource
def load_vosk_model():
    try:
        from vosk import Model, KaldiRecognizer
        model_path = "vosk-model-small-en-us-0.15"
        if not os.path.exists(model_path):
            st.warning("Downloading Vosk model... This may take a few minutes.")
            import urllib.request
            import zipfile
            url = "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
            urllib.request.urlretrieve(url, "vosk-model.zip")
            with zipfile.ZipFile("vosk-model.zip", 'r') as zip_ref:
                zip_ref.extractall(".")
            os.remove("vosk-model.zip")
        return Model(model_path)
    except Exception as e:
        st.error(f"Error loading Vosk model: {str(e)}")
        return None

# Set up the Streamlit app
st.set_page_config(page_title="Fraud Suraksha - Scam Detection Assistant", page_icon="🛡️")

# App title and description
st.title("🛡️ Fraud Suraksha")
st.subheader("AI-powered Fraud Detection Assistant")
st.markdown("""
This app helps you verify if a message, person, or situation might be fraudulent.
Simply describe the situation, and our AI will analyze it for potential fraud signals.
You can interact with me through voice or text!
""")

# Check for required API keys
if not GOOGLE_API_KEY:
    st.warning("⚠️ Google API key not found. Some features may be limited.")
    st.info("Please add your Google API key to the .env file to enable all features.")

# Initialize session state for voice input
if "is_recording" not in st.session_state:
    st.session_state.is_recording = False
if "voice_text" not in st.session_state:
    st.session_state.voice_text = ""
if "audio_queue" not in st.session_state:
    st.session_state.audio_queue = queue.Queue()
if "voice_settings" not in st.session_state:
    st.session_state.voice_settings = {
        "rate": 150,  # Default speech rate
        "volume": 0.9,  # Default volume
        "language": "en-US",  # Default language
        "voice_type": "deep",  # Default voice type
        "stt_provider": "vosk",  # Set Vosk as default STT provider
        "use_api_key": False  # Vosk doesn't need API key
    }

# Initialize message store for chat history
def get_session_history(session_id):
    """Get or create chat history for a session."""
    if "message_store" not in st.session_state:
        st.session_state.message_store = {}
    
    if session_id not in st.session_state.message_store:
        st.session_state.message_store[session_id] = ChatMessageHistory()
        # Initialize with system message
        st.session_state.message_store[session_id].add_message(
            SystemMessage(content="You are Fraud Suraksha, an AI assistant that helps users verify if messages, people, or situations might be fraudulent. "
            "Remember details from our conversation, especially the user's name if they share it.")
        )
        
    return st.session_state.message_store[session_id]

def get_pdf_hash(pdf_path):
    """Calculate hash of PDF file to detect changes."""
    with open(pdf_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def needs_database_update():
    """Check if the database needs to be updated."""
    chroma_dir = "chroma_db"
    pdf_path = Path("GMaps.pdf")
    
    # If database doesn't exist, it needs to be created
    if not os.path.exists(chroma_dir):
        return True
        
    # If PDF doesn't exist, we can't check for updates
    if not pdf_path.exists():
        return False
        
    # Check if PDF hash has changed
    current_hash = get_pdf_hash(pdf_path)
    hash_file = Path(chroma_dir) / "pdf_hash.txt"
    
    if not hash_file.exists():
        return True
        
    with open(hash_file, 'r') as f:
        stored_hash = f.read().strip()
        
    return current_hash != stored_hash

def update_database():
    """Update the vector database with current PDF content."""
    try:
        # Initialize embeddings
        gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        
        # Load the PDF using relative path
        current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
        pdf_path = current_dir / "GMaps.pdf"
        
        if not pdf_path.exists():
            # Fallback to alternative locations
            potential_paths = [
                Path("./datafiles/GMaps.pdf"),  # Current directory
                Path("Google Maps Scams.pdf"),  # Alternative filename
            ]
            
            for path in potential_paths:
                if path.exists():
                    pdf_path = path
                    break
            else:
                raise FileNotFoundError("Could not find the PDF file with scam information")
        
        loader = PyPDFLoader(str(pdf_path))
        doc = loader.load()
        
        # Split the document
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(doc)
        
        # Create vector store and retriever
        chroma_dir = "chroma_db"
        if os.path.exists(chroma_dir):
            shutil.rmtree(chroma_dir)
            
        os.makedirs(chroma_dir, exist_ok=True)
            
        # Create the vector store with explicit persistent directory
        vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=gemini_embeddings, 
            persist_directory=chroma_dir
        )
        
        # Save the current PDF hash
        with open(Path(chroma_dir) / "pdf_hash.txt", 'w') as f:
            f.write(get_pdf_hash(pdf_path))
            
        return vectorstore.as_retriever()
        
    except Exception as e:
        raise Exception(f"Failed to update database: {str(e)}")

# Initialize RAG chain with proper error handling
@st.cache_resource
def initialize_rag_chain():
    try:
        # Initialize embeddings and model
        gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        model = ChatGoogleGenerativeAI(
            model="gemini-2.0-flash",
            convert_system_message_to_human=True,  # Important: Gemini doesn't support system messages directly
            temperature=0.7,
            max_output_tokens=2048,  # Increased token limit for more detailed responses
        )
        
        # Check if database needs updating
        if needs_database_update():
            retriever = update_database()
        else:
            # Load existing database
            chroma_dir = "chroma_db"
            vectorstore = Chroma(
                persist_directory=chroma_dir,
                embedding_function=gemini_embeddings
            )
            retriever = vectorstore.as_retriever()
        
        # Define the system prompt to include in the retrieval context
        system_context = (
            "You are an AI-powered fraud detection assistant designed to help users verify whether a person, message, or situation is fraudulent or safe. "
            "Use the following retrieved context to analyze scam patterns and assess the fraud risk score. "
            "If you don't have enough data to confirm, suggest caution and advise the user to be careful. "
            "Ask relevant follow-up questions if needed to gather more details before making a decision. "
            "Provide structured responses, including fraud risk score, detected red flags, and recommended actions. "
            "Never generate fake reports, financial guarantees, or unverifiable claims. "
            "Remember personal details that users share with you, such as their name."
            "\n\n"
            "{context}"
        )
        
        # Create chat prompt template with history placeholder
        chat_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_context),
                MessagesPlaceholder(variable_name="chat_history"),  # Include chat history
                ("human", "{input}"),
            ]
        )
        
        # Create the question answering chain
        question_answering_chain = create_stuff_documents_chain(model, chat_prompt)
        
        # Create the retrieval chain
        rag_chain = create_retrieval_chain(retriever, question_answering_chain)
        
        # Set up conversation memory with the correct configuration
        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",  # Key for input in the chain
            history_messages_key="chat_history",  # Key for history in the prompt
            output_messages_key="answer",  # Key for output in the chain response
        )
        
        return conversational_rag_chain, None
    
    except Exception as e:
        return None, str(e)

# Initialize RAG chain or display error
rag_chain_result, error_message = initialize_rag_chain()

if error_message:
    st.error(f"⚠️ Error initializing the AI assistant: {error_message}")
    st.info("The application is running in fallback mode. Some features may be limited.")

# Initialize session
if "session_id" not in st.session_state:
    st.session_state.session_id = "user_session_" + str(hash(str(st.session_state)))

# Display chat messages
if "messages" not in st.session_state:
    welcome_message = "Hello! I'm Fraud Suraksha, your AI-powered fraud detection assistant. You can interact with me through voice or text. Describe a suspicious situation, message, or person, and I'll help you assess if it might be a scam."
    st.session_state.messages = [
        {"role": "assistant", "content": welcome_message}
    ]
    
    # Initialize the chat history with the welcome message
    chat_history = get_session_history(st.session_state.session_id)
    chat_history.add_message(
        AIMessage(content=welcome_message)
    )
    
    # Speak the welcome message
    speak_text(welcome_message, use_deep_voice=True)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Add sidebar with information and voice settings
with st.sidebar:
    st.header("About Fraud Suraksha")
    st.markdown("""
    ### How to use this app:
    
    1. Choose your preferred interaction method (voice or text)
    2. Describe a suspicious message, call, or situation
    3. Our AI will analyze it against known scam patterns
    4. Get a risk assessment and recommended actions
    
    ### Voice Interaction:
    - Click the microphone button to start recording
    - Speak clearly into your microphone
    - Wait for the AI to process your input
    - Listen to the response
    
    ### Common fraud types we can detect:
    - Google Maps scams
    - Fake reviews/ratings requests
    - Phishing attempts
    - Advanced fee fraud
    - Impersonation scams
    
    ### Disclaimer
    This tool provides analysis based on known patterns but cannot guarantee detection of all scams. Always exercise caution with suspicious communications.
    """)
    
    # Voice settings
    st.markdown("### 🎙️ Voice Settings")
    
    # Only show Vosk as the STT provider
    st.session_state.voice_settings["stt_provider"] = "vosk"
    st.info("Using Vosk for offline speech recognition")
    
    st.session_state.voice_settings["rate"] = st.slider(
        "Speech Rate", 
        min_value=100, 
        max_value=200, 
        value=st.session_state.voice_settings["rate"],
        key="rate_slider"
    )
    st.session_state.voice_settings["volume"] = st.slider(
        "Volume", 
        min_value=0.0, 
        max_value=1.0, 
        value=st.session_state.voice_settings["volume"],
        key="volume_slider"
    )
    st.session_state.voice_settings["language"] = st.selectbox(
        "Language",
        ["en-US", "en-IN", "hi-IN"],
        key="language_select"
    )
    st.session_state.voice_settings["voice_type"] = st.selectbox(
        "Voice Type",
        ["deep", "natural"],
        key="voice_type_select"
    )
    
    # Show API key status for other services
    if not GOOGLE_API_KEY:
        st.warning("⚠️ Google API key not found. Some features may be limited.")
        st.info("Please add your Google API key to the .env file to enable all features.")
    else:
        st.success("✅ Google API key is configured")

# Add voice input interface in the main interface
st.markdown("### 🎤 Voice Input")
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("🎤 Start Recording", key="start_recording", disabled=st.session_state.is_recording):
        start_recording()

with col2:
    if st.button("⏹️ Stop Recording", key="stop_recording", disabled=not st.session_state.is_recording):
        st.session_state.is_recording = False
        speak_text("Recording stopped.", use_deep_voice=True)

with col3:
    st.markdown("🎙️ Recording Status")
    if st.session_state.is_recording:
        st.info("🎤 Recording in progress...")
        with st.spinner("Listening..."):
            while not st.session_state.audio_queue.empty():
                message = st.session_state.audio_queue.get()
                st.info(message)

# Display voice input text with a more conversational layout
if st.session_state.voice_text:
    st.markdown("### 💬 Your Voice Input")
    st.markdown(f"""
    <div style='background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin: 10px 0;'>
        <p style='font-size: 16px; margin: 0;'>{st.session_state.voice_text}</p>
    </div>
    """, unsafe_allow_html=True)
    
    if st.button("Send Voice Input"):
        prompt = st.session_state.voice_text
        st.session_state.voice_text = ""
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message with a conversational style
        with st.chat_message("user"):
            st.markdown(f"""
            <div style='background-color: #e3f2fd; padding: 15px; border-radius: 10px; margin: 5px 0;'>
                <p style='font-size: 16px; margin: 0;'>{prompt}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Process the voice input and display AI response
        with st.chat_message("assistant"):
            if not rag_chain_result:
                fallback_response = (
                    "⚠️ I'm currently having trouble connecting to my knowledge base. "
                    "Here are some general tips about fraud detection:\n\n"
                    "🚨 General Safety Guidelines:\n"
                    "- Be wary of unexpected communications asking for personal information\n"
                    "- Don't click on suspicious links or download attachments from unknown sources\n"
                    "- Verify the identity of any business or person through official channels\n"
                    "- Be suspicious of requests for payment through gift cards or wire transfers\n"
                    "- Take time to research before making decisions - scammers often create urgency\n\n"
                    "📞 Important Contacts:\n"
                    "- Indian Cyber Crime Portal: https://cybercrime.gov.in , https://sancharsaathi.gov.in \n"
                    "- Cyber Fraud Helpline: 1930\n\n"
                    "Please try again later when our connection to the AI service is restored."
                )
                st.markdown(f"""
                <div style='background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 5px 0;'>
                    <p style='font-size: 16px; margin: 0;'>{fallback_response}</p>
                </div>
                """, unsafe_allow_html=True)
                speak_text(fallback_response, use_deep_voice=True)
                st.session_state.messages.append({"role": "assistant", "content": fallback_response})
            else:
                try:
                    with st.spinner("🔍 Analyzing your message..."):
                        response = rag_chain_result.invoke(
                            {"input": prompt},
                            config={
                                "configurable": {
                                    "session_id": st.session_state.session_id
                                }
                            },
                        )
                        ai_response = response["answer"]
                        st.markdown(f"""
                        <div style='background-color: #f8f9fa; padding: 15px; border-radius: 10px; margin: 5px 0;'>
                            <p style='font-size: 16px; margin: 0;'>{ai_response}</p>
                        </div>
                        """, unsafe_allow_html=True)
                        speak_text(ai_response, use_deep_voice=True)
                        st.session_state.messages.append({"role": "assistant", "content": ai_response})
                except Exception as e:
                    error_response = (
                        "⚠️ I apologize, but I'm experiencing technical difficulties at the moment. "
                        "Please try again with your question."
                    )
                    st.markdown(f"""
                    <div style='background-color: #ffebee; padding: 15px; border-radius: 10px; margin: 5px 0;'>
                        <p style='font-size: 16px; margin: 0;'>{error_response}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    speak_text(error_response, use_deep_voice=True)
                    st.session_state.messages.append({"role": "assistant", "content": error_response})
                    st.error(f"Error: {str(e)}", icon="🚨")

# Add a visual indicator for recording status
if st.session_state.is_recording:
    st.markdown("""
    <div style='background-color: #ffebee; padding: 15px; border-radius: 10px; margin: 10px 0; text-align: center;'>
        <h3 style='color: #d32f2f; margin: 0;'>🎤 Recording Active</h3>
        <p style='margin: 5px 0;'>I'm listening to you...</p>
    </div>
    """, unsafe_allow_html=True)

# Add text input as a fallback
if prompt := st.chat_input("Or type your message here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        if not rag_chain_result:
            fallback_response = (
                "⚠️ I'm currently having trouble connecting to my knowledge base. "
                "Here are some general tips about fraud detection:\n\n"
                "🚨 General Safety Guidelines:\n"
                "- Be wary of unexpected communications asking for personal information\n"
                "- Don't click on suspicious links or download attachments from unknown sources\n"
                "- Verify the identity of any business or person through official channels\n"
                "- Be suspicious of requests for payment through gift cards or wire transfers\n"
                "- Take time to research before making decisions - scammers often create urgency\n\n"
                "📞 Important Contacts:\n"
                "- Indian Cyber Crime Portal: https://cybercrime.gov.in , https://sancharsaathi.gov.in \n"
                "- Cyber Fraud Helpline: 1930\n\n"
                "Please try again later when our connection to the AI service is restored."
            )
            st.write(fallback_response)
            speak_text(fallback_response, use_deep_voice=True)
            st.session_state.messages.append({"role": "assistant", "content": fallback_response})
        else:
            try:
                with st.spinner("🔍 Analyzing..."):
                    response = rag_chain_result.invoke(
                        {"input": prompt},
                        config={
                            "configurable": {
                                "session_id": st.session_state.session_id
                            }
                        },
                    )
                    ai_response = response["answer"]
                    st.write(ai_response)
                    speak_text(ai_response, use_deep_voice=True)
                    st.session_state.messages.append({"role": "assistant", "content": ai_response})
            except Exception as e:
                error_response = (
                    "⚠️ I apologize, but I'm experiencing technical difficulties at the moment. "
                    "Please try again with your question."
                )
                st.write(error_response)
                speak_text(error_response, use_deep_voice=True)
                st.session_state.messages.append({"role": "assistant", "content": error_response})
                st.error(f"Error: {str(e)}", icon="🚨")
