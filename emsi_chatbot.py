import streamlit as st
import ollama

# --- Configuration ---
# You must ensure Ollama is running and accessible at this host.
OLLAMA_HOST = 'http://localhost:11434'
# Attempt to initialize the Ollama client
try:
    client = ollama.Client(host=OLLAMA_HOST)
    OLLAMA_CONNECTED = True
except Exception:
    OLLAMA_CONNECTED = False
    
# Configure Streamlit page
st.set_page_config(page_title="Ollama Llama3 Parameter Chatbot", layout="wide")
st.title("🤖 Llama3 Chatbot with Custom Parameters (via Ollama)")
st.caption("Adjust generation settings like Temperature and Top-P in the sidebar.")

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Sidebar for Model Parameters ---
with st.sidebar:
    st.header("⚙️ Model Configuration")
    
    if not OLLAMA_CONNECTED:
        st.error(f"Cannot connect to Ollama host at {OLLAMA_HOST}. Please ensure Ollama is running.")
    
    # Model Selection (Ensure llama3:latest is pulled)
    selected_model = st.selectbox(
        "Select Ollama Model", 
        ["llama3:latest", "mistral:latest"], 
        index=0, 
        disabled=not OLLAMA_CONNECTED
    )
    
    st.markdown("---")
    st.subheader("Sampling Parameters")

    # Temperature (Controls randomness/creativity)
    st.session_state.temperature = st.slider(
        "Temperature", min_value=0.0, max_value=2.0, value=0.7, step=0.05,
        help="Controls randomness. Higher values (e.g., 1.0) make the output more creative/risky.",
        disabled=not OLLAMA_CONNECTED
    )

    # Top-P (Nucleus sampling - Filters tokens by cumulative probability)
    st.session_state.top_p = st.slider(
        "Top-P", min_value=0.0, max_value=1.0, value=0.9, step=0.01,
        help="Filters tokens based on cumulative probability mass. e.g., 0.9 means sample from the smallest set of tokens whose cumulative probability exceeds 0.9.",
        disabled=not OLLAMA_CONNECTED
    )

    # Top-K (Filters tokens by rank)
    st.session_state.top_k = st.slider(
        "Top-K", min_value=0, max_value=100, value=40, step=1,
        help="Limits token selection to the top K most likely options.",
        disabled=not OLLAMA_CONNECTED
    )

    # Max Tokens (Controls response length - maps to num_predict in Ollama)
    st.session_state.max_tokens = st.slider(
        "Max Response Tokens (num_predict)", min_value=50, max_value=4096, value=512, step=50,
        help="Maximum number of tokens the model will generate in the response.",
        disabled=not OLLAMA_CONNECTED
    )

    st.markdown("---")
    if OLLAMA_CONNECTED:
        st.success(f"Connected to Ollama host: **{OLLAMA_HOST}**")
        st.caption("Ensure you have the selected model pulled (e.g., `ollama pull llama3:latest`).")


# --- Chat Interface and Logic ---

if not OLLAMA_CONNECTED:
    st.stop() # Stop the app if Ollama isn't connected

# Display existing messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle user input
if prompt := st.chat_input("Ask a question..."):
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response from Ollama
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # 1. Map Streamlit state to Ollama API options
        ollama_options = {
            "temperature": st.session_state.temperature,
            "top_p": st.session_state.top_p,
            "top_k": st.session_state.top_k,
            "num_predict": st.session_state.max_tokens, # Ollama uses 'num_predict' for max tokens
        }

        # 2. Format messages for Ollama API (only need role and content)
        messages_for_ollama = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
        
        try:
            # 3. Stream the response from the model
            stream = client.chat(
                model=selected_model, 
                messages=messages_for_ollama,
                stream=True,
                options=ollama_options # Pass the custom parameters here
            )

            for chunk in stream:
                if 'content' in chunk['message']:
                    full_response += chunk['message']['content']
                    message_placeholder.markdown(full_response + "▌") # Update with a blinking cursor
            
            message_placeholder.markdown(full_response) # Final update without cursor

        except ollama.ResponseError as e:
            error_message = f"Ollama Error: The model '{selected_model}' might not be pulled or the request failed. Details: {e}"
            st.error(error_message)
            full_response = "An error occurred."
        except Exception as e:
            st.error(f"An unexpected error occurred: {e}")
            full_response = "An unexpected error occurred."

    
    # 4. Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})