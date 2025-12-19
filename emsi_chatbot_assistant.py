import streamlit as st
import ollama
from audio_recorder_streamlit import audio_recorder
import speech_recognition as sr
import os

# --- Configuration ---
OLLAMA_HOST = 'http://localhost:11434'
try:
    client = ollama.Client(host=OLLAMA_HOST)
    OLLAMA_CONNECTED = True
except Exception:
    OLLAMA_CONNECTED = False

recognizer = sr.Recognizer()
    
st.set_page_config(page_title="Ollama Llama3 Chatbot Vocal", layout="wide")
st.title("🤖 Llama3 Chatbot avec Assistant Vocal")
st.caption("Cliquez sur le micro pour parler ou écrivez votre question.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "audio_key" not in st.session_state:
    st.session_state.audio_key = 0

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Model Configuration")
    
    if not OLLAMA_CONNECTED:
        st.error(f"Cannot connect to Ollama at {OLLAMA_HOST}.")
    
    selected_model = st.selectbox(
        "Select Model", 
        ["llama3:latest", "mistral:latest"], 
        index=0, 
        disabled=not OLLAMA_CONNECTED
    )
    
    st.markdown("---")
    st.subheader("Sampling Parameters")

    st.session_state.temperature = st.slider(
        "Temperature", 0.0, 2.0, 0.7, 0.05,
        disabled=not OLLAMA_CONNECTED
    )

    st.session_state.top_p = st.slider(
        "Top-P", 0.0, 1.0, 0.9, 0.01,
        disabled=not OLLAMA_CONNECTED
    )

    st.session_state.top_k = st.slider(
        "Top-K", 0, 100, 40, 1,
        disabled=not OLLAMA_CONNECTED
    )

    st.session_state.max_tokens = st.slider(
        "Max Tokens", 50, 4096, 1024, 50,
        disabled=not OLLAMA_CONNECTED
    )

    st.markdown("---")
    if OLLAMA_CONNECTED:
        st.success(f"Connected to **{OLLAMA_HOST}**")

# --- Chat Interface ---
if not OLLAMA_CONNECTED:
    st.stop()

# Display existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Audio Input ---
st.markdown("### 🎤 Enregistrement vocal")
audio_bytes = audio_recorder(
    text="Cliquez pour parler",
    recording_color="#e74c3c",
    neutral_color="#3498db",
    icon_size="3x",
    key=f"audio_recorder_{st.session_state.audio_key}"
)

# Traiter l'audio si présent
if audio_bytes:
    with st.spinner("🎧 Transcription en cours..."):
        try:
            # Sauvegarder temporairement en WAV
            temp_wav = "temp_audio.wav"
            with open(temp_wav, "wb") as f:
                f.write(audio_bytes)
            
            # Lire avec SpeechRecognition
            with sr.AudioFile(temp_wav) as source:
                audio_data = recognizer.record(source)
                prompt = recognizer.recognize_google(audio_data, language="fr-FR")
            
            prompt = prompt.strip()
            
            # Supprimer fichier temp
            if os.path.exists(temp_wav):
                os.remove(temp_wav)
            
        except sr.UnknownValueError:
            st.error("❌ Je n'ai pas compris l'audio. Réessayez.")
            prompt = None
        except sr.RequestError as e:
            st.error(f"❌ Erreur du service de reconnaissance: {e}")
            prompt = None
        except Exception as e:
            st.error(f"❌ Erreur: {e}")
            prompt = None
    
    if prompt:
        st.success(f"**Vous avez dit:** {prompt}")
        
        # Ajouter message utilisateur
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)

        # Générer réponse
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""
            
            ollama_options = {
                "temperature": st.session_state.temperature,
                "top_p": st.session_state.top_p,
                "top_k": st.session_state.top_k,
                "num_predict": st.session_state.max_tokens,
            }

            messages_for_ollama = [
                {"role": m["role"], "content": m["content"]} 
                for m in st.session_state.messages
            ]
            
            try:
                stream = client.chat(
                    model=selected_model, 
                    messages=messages_for_ollama,
                    stream=True,
                    options=ollama_options
                )

                for chunk in stream:
                    if 'content' in chunk['message']:
                        full_response += chunk['message']['content']
                        message_placeholder.markdown(full_response + "▌")
                
                message_placeholder.markdown(full_response)

            except Exception as e:
                st.error(f"Erreur: {e}")
                full_response = "Une erreur est survenue."

        # Sauvegarder réponse
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        
        # Incrémenter la clé pour forcer nouveau recorder
        st.session_state.audio_key += 1
        st.rerun()

# --- Text Input (alternative) ---
st.markdown("### ✍️ Ou écrivez votre question")
if text_prompt := st.chat_input("Tapez votre question..."):
    st.session_state.messages.append({"role": "user", "content": text_prompt})
    
    with st.chat_message("user"):
        st.markdown(text_prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        ollama_options = {
            "temperature": st.session_state.temperature,
            "top_p": st.session_state.top_p,
            "top_k": st.session_state.top_k,
            "num_predict": st.session_state.max_tokens,
        }

        messages_for_ollama = [
            {"role": m["role"], "content": m["content"]} 
            for m in st.session_state.messages
        ]
        
        try:
            stream = client.chat(
                model=selected_model, 
                messages=messages_for_ollama,
                stream=True,
                options=ollama_options
            )

            for chunk in stream:
                if 'content' in chunk['message']:
                    full_response += chunk['message']['content']
                    message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"Erreur: {e}")
            full_response = "Une erreur est survenue."

    st.session_state.messages.append({"role": "assistant", "content": full_response})