import streamlit as st
import tempfile
from gtts import gTTS
from groq import Groq
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
import os

# ------------------------------
# Setup
# ------------------------------
st.set_page_config(page_title="Groq Voice Assistant", page_icon="🎙️")
st.title("🎙️ Groq Voice Assistant with LangChain")

# Load Groq API key
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("⚠️ Please set GROQ_API_KEY in your environment!")
    st.stop()

# Groq client
groq_client = Groq(api_key=GROQ_API_KEY)

# LangChain Chat Model
llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="mixtral-8x7b-32768",  # You can switch to "llama3-8b-8192"
    temperature=0.6,
    max_tokens=512
)

# ------------------------------
# Voice Recorder (Upload)
# ------------------------------
st.subheader("Step 1: Upload or Record Your Voice")
audio_file = st.file_uploader("Upload your voice (WAV/MP3)", type=["wav", "mp3"])

if audio_file is not None:
    # Save to temp file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(audio_file.read())
        temp_path = temp_audio.name

    # ------------------------------
    # Step 2: Transcribe with Groq Whisper
    # ------------------------------
    with open(temp_path, "rb") as f:
        transcription = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=f
        )

    user_text = transcription.text
    st.success(f"📝 Transcribed: {user_text}")

    # ------------------------------
    # Step 3: Get Response from Groq LLM
    # ------------------------------
    with st.spinner("🤖 Thinking..."):
        response = llm.invoke([HumanMessage(content=user_text)])

    ai_text = response.content
    st.info(f"🤖 AI Response: {ai_text}")

    # ------------------------------
    # Step 4: Speak Response with gTTS
    # ------------------------------
    tts = gTTS(ai_text)
    tts.save("output.mp3")
    st.audio("output.mp3", format="audio/mp3")
