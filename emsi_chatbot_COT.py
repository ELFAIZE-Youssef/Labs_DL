import streamlit as st
import ollama
import re

# --- Configuration ---
OLLAMA_HOST = 'http://localhost:11434'
try:
    client = ollama.Client(host=OLLAMA_HOST)
    OLLAMA_CONNECTED = True
except Exception:
    OLLAMA_CONNECTED = False
    
st.set_page_config(page_title="Ollama Llama3 Parameter Chatbot", layout="wide")
st.title("🤖 Llama3 Chatbot with Chain of Thoughts")
st.caption("Le chatbot raisonne étape par étape avant de répondre.")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Model Configuration")
    
    if not OLLAMA_CONNECTED:
        st.error(f"Cannot connect to Ollama host at {OLLAMA_HOST}.")
    
    selected_model = st.selectbox(
        "Select Ollama Model", 
        ["llama3:latest", "mistral:latest"], 
        index=0, 
        disabled=not OLLAMA_CONNECTED
    )
    
    st.markdown("---")
    st.subheader("Sampling Parameters")

    st.session_state.temperature = st.slider(
        "Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.05,
        disabled=not OLLAMA_CONNECTED
    )

    st.session_state.top_p = st.slider(
        "Top-P", min_value=0.0, max_value=1.0, value=0.9, step=0.01,
        disabled=not OLLAMA_CONNECTED
    )

    st.session_state.top_k = st.slider(
        "Top-K", min_value=0, max_value=100, value=40, step=1,
        disabled=not OLLAMA_CONNECTED
    )

    st.session_state.max_tokens = st.slider(
        "Max Response Tokens", min_value=50, max_value=4096, value=1024, step=50,
        disabled=not OLLAMA_CONNECTED
    )

    st.markdown("---")
    st.session_state.use_cot = st.checkbox("Activer Chain of Thoughts", value=True)
    
    if OLLAMA_CONNECTED:
        st.success(f"Connected to **{OLLAMA_HOST}**")

# --- Chat Interface ---
if not OLLAMA_CONNECTED:
    st.stop()

# Display existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "assistant" and "reasoning" in message:
            # Afficher uniquement la réponse
            st.markdown(message["content"])
            # Expander pour voir le raisonnement
            with st.expander("🧠 Voir le raisonnement"):
                st.markdown(message["reasoning"])
        else:
            st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        ollama_options = {
            "temperature": st.session_state.temperature,
            "top_p": st.session_state.top_p,
            "top_k": st.session_state.top_k,
            "num_predict": st.session_state.max_tokens,
        }

        messages_for_ollama = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        
        if st.session_state.use_cot:
            messages_for_ollama[-1]["content"] = f"""{prompt}

Réponds en utilisant ce format exact:

## Raisonnement
[Explique ton processus de réflexion étape par étape]

## Réponse
[Ta réponse finale et claire]"""
        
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
            
            message_placeholder.empty()  # Effacer le placeholder

        except ollama.ResponseError as e:
            st.error(f"Ollama Error: {e}")
            full_response = "An error occurred."
        except Exception as e:
            st.error(f"Unexpected error: {e}")
            full_response = "An unexpected error occurred."

    # Séparer et afficher proprement
    if "## Raisonnement" in full_response and "## Réponse" in full_response:
        parts = full_response.split("## Réponse")
        reasoning = parts[0].replace("## Raisonnement", "").strip()
        answer = parts[1].strip()
        
        # Afficher SEULEMENT la réponse visible
        with st.chat_message("assistant"):
            st.markdown(answer)
            # Expander pour le raisonnement (caché par défaut)
            with st.expander("🧠 Voir le raisonnement"):
                st.markdown(reasoning)
        
        st.session_state.messages.append({
            "role": "assistant", 
            "content": answer,
            "reasoning": reasoning
        })
    else:
        with st.chat_message("assistant"):
            st.markdown(full_response)
        st.session_state.messages.append({"role": "assistant", "content": full_response})