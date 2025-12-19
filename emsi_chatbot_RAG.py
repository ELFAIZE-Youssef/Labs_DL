import streamlit as st
import ollama
from pathlib import Path
import tempfile
import numpy as np
from typing import List, Dict
import PyPDF2
import docx
import chromadb
from chromadb.config import Settings

# --- Configuration ---
OLLAMA_HOST = 'http://localhost:11434'
EMBEDDING_MODEL = 'nomic-embed-text:latest'  # Ollama embedding model
CHUNK_SIZE = 500  # Characters per chunk
CHUNK_OVERLAP = 50  # Overlap between chunks

# --- Initialize Ollama Client ---
try:
    client = ollama.Client(host=OLLAMA_HOST)
    OLLAMA_CONNECTED = True
except Exception:
    OLLAMA_CONNECTED = False

# --- Initialize ChromaDB ---
@st.cache_resource
def init_vectorstore():
    """Initialize ChromaDB vector store"""
    chroma_client = chromadb.Client(Settings(
        anonymized_telemetry=False,
        is_persistent=False
    ))
    return chroma_client

# --- Document Processing Functions ---
def extract_text_from_pdf(file) -> str:
    """Extract text from PDF file"""
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text

def extract_text_from_docx(file) -> str:
    """Extract text from DOCX file"""
    doc = docx.Document(file)
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text

def extract_text_from_txt(file) -> str:
    """Extract text from TXT file"""
    return file.read().decode('utf-8')

def extract_text(file) -> str:
    """Extract text from uploaded file based on type"""
    file_extension = Path(file.name).suffix.lower()
    
    if file_extension == '.pdf':
        return extract_text_from_pdf(file)
    elif file_extension == '.docx':
        return extract_text_from_docx(file)
    elif file_extension == '.txt':
        return extract_text_from_txt(file)
    else:
        raise ValueError(f"Unsupported file type: {file_extension}")

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks"""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        
        # Try to break at sentence boundary
        if end < text_length:
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            break_point = max(last_period, last_newline)
            
            if break_point > chunk_size * 0.5:  # Only break if we're past halfway
                end = start + break_point + 1
                chunk = text[start:end]
        
        chunks.append(chunk.strip())
        start = end - overlap
    
    return [c for c in chunks if c]  # Remove empty chunks

def get_embedding(text: str) -> List[float]:
    """Get embedding for text using Ollama"""
    try:
        response = client.embeddings(model=EMBEDDING_MODEL, prompt=text)
        return response['embedding']
    except Exception as e:
        st.error(f"Error generating embedding: {e}")
        return None

def create_vector_store(chunks: List[str], collection_name: str = "documents"):
    """Create vector store from text chunks"""
    chroma_client = init_vectorstore()
    
    # Delete collection if it exists
    try:
        chroma_client.delete_collection(name=collection_name)
    except:
        pass
    
    # Create new collection
    collection = chroma_client.create_collection(name=collection_name)
    
    # Generate embeddings and add to collection
    progress_bar = st.progress(0)
    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        if embedding:
            collection.add(
                embeddings=[embedding],
                documents=[chunk],
                ids=[f"chunk_{i}"]
            )
        progress_bar.progress((i + 1) / len(chunks))
    
    progress_bar.empty()
    return collection

def search_similar_chunks(query: str, collection, top_k: int = 3) -> List[str]:
    """Search for similar chunks using semantic search"""
    query_embedding = get_embedding(query)
    if not query_embedding:
        return []
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    return results['documents'][0] if results['documents'] else []

# --- Streamlit UI Configuration ---
st.set_page_config(page_title="Ollama RAG Chatbot", layout="wide")
st.title("🤖 Llama3 RAG Chatbot with Custom Parameters")
st.caption("Upload documents and ask questions based on their content!")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_collection" not in st.session_state:
    st.session_state.vector_collection = None
if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = []
if "rag_enabled" not in st.session_state:
    st.session_state.rag_enabled = False
if "show_clear_confirm" not in st.session_state:
    st.session_state.show_clear_confirm = False
if "show_new_confirm" not in st.session_state:
    st.session_state.show_new_confirm = False

# --- Sidebar Configuration ---
with st.sidebar:
    st.header("⚙️ Model Configuration")
    
    if not OLLAMA_CONNECTED:
        st.error(f"Cannot connect to Ollama at {OLLAMA_HOST}. Ensure Ollama is running.")
    
    # Model Selection
    selected_model = st.selectbox(
        "Select Chat Model",
        ["llama3:latest", "llama3.1:latest", "mistral:latest"],
        index=0,
        disabled=not OLLAMA_CONNECTED
    )
    
    st.markdown("---")
    st.subheader("📄 Document Upload (RAG)")
    
    # RAG Toggle
    st.session_state.rag_enabled = st.checkbox(
        "Enable RAG",
        value=st.session_state.rag_enabled,
        help="Use uploaded documents to answer questions",
        disabled=not OLLAMA_CONNECTED
    )
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Upload documents (PDF, DOCX, TXT)",
        type=['pdf', 'docx', 'txt'],
        accept_multiple_files=True,
        disabled=not OLLAMA_CONNECTED
    )
    
    # Process uploaded files
    if uploaded_files:
        if st.button("Process Documents", disabled=not OLLAMA_CONNECTED):
            with st.spinner("Processing documents..."):
                all_chunks = []
                processed_names = []
                
                for uploaded_file in uploaded_files:
                    try:
                        # Extract text
                        text = extract_text(uploaded_file)
                        
                        # Chunk text
                        chunks = chunk_text(text)
                        all_chunks.extend(chunks)
                        processed_names.append(uploaded_file.name)
                        
                    except Exception as e:
                        st.error(f"Error processing {uploaded_file.name}: {e}")
                
                if all_chunks:
                    # Create vector store
                    st.session_state.vector_collection = create_vector_store(all_chunks)
                    st.session_state.documents_processed = processed_names
                    st.success(f"Processed {len(all_chunks)} chunks from {len(processed_names)} documents!")
    
    # Show processed documents
    if st.session_state.documents_processed:
        st.info(f"📚 Loaded: {', '.join(st.session_state.documents_processed)}")
        if st.button("Clear Documents"):
            st.session_state.vector_collection = None
            st.session_state.documents_processed = []
            st.session_state.rag_enabled = False
            st.rerun()
    
    st.markdown("---")
    st.subheader("💬 Chat Management")
    
    # Clear chat button
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", 
                    disabled=not OLLAMA_CONNECTED or len(st.session_state.messages) == 0, 
                    use_container_width=True,
                    help="Clear the current conversation history"):
            st.session_state.messages = []
            st.success("✅ Chat cleared!")
            st.rerun()
    
    with col2:
        if st.button("🔄 New Chat", 
                    disabled=not OLLAMA_CONNECTED, 
                    use_container_width=True,
                    help="Start fresh - clears chat and documents"):
            st.session_state.messages = []
            st.session_state.vector_collection = None
            st.session_state.documents_processed = []
            st.session_state.rag_enabled = False
            st.success("✅ New chat started!")
            st.rerun()
    
    # Show chat stats
    if st.session_state.messages:
        num_messages = len(st.session_state.messages)
        num_user = len([m for m in st.session_state.messages if m["role"] == "user"])
        num_assistant = len([m for m in st.session_state.messages if m["role"] == "assistant"])
        st.caption(f"📊 Messages: {num_messages} (User: {num_user}, Assistant: {num_assistant})")
        
        # Export chat functionality
        if st.button("💾 Export Chat", use_container_width=True, help="Download chat history as markdown"):
            chat_export = "# Chat Export\n\n"
            chat_export += f"**Model:** {selected_model}\n"
            chat_export += f"**Total Messages:** {num_messages}\n"
            chat_export += f"**Documents Loaded:** {', '.join(st.session_state.documents_processed) if st.session_state.documents_processed else 'None'}\n\n"
            chat_export += "---\n\n"
            
            for i, msg in enumerate(st.session_state.messages, 1):
                role = "**User**" if msg["role"] == "user" else "**Assistant**"
                chat_export += f"### Message {i} - {role}\n\n{msg['content']}\n\n"
                if "sources" in msg and msg["sources"]:
                    chat_export += "**Sources:**\n"
                    for j, source in enumerate(msg["sources"], 1):
                        preview = source[:200] + "..." if len(source) > 200 else source
                        chat_export += f"{j}. {preview}\n\n"
                chat_export += "---\n\n"
            
            st.download_button(
                label="📥 Download Chat History",
                data=chat_export,
                file_name=f"chat_export_{selected_model.replace(':', '_')}.md",
                mime="text/markdown",
                use_container_width=True
            )
    
    st.markdown("---")
    st.subheader("🎛️ Sampling Parameters")
    
    # Temperature
    st.session_state.temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.7,
        step=0.05,
        help="Controls randomness. Higher = more creative.",
        disabled=not OLLAMA_CONNECTED
    )
    
    # Top-P
    st.session_state.top_p = st.slider(
        "Top-P",
        min_value=0.0,
        max_value=1.0,
        value=0.9,
        step=0.01,
        help="Nucleus sampling threshold.",
        disabled=not OLLAMA_CONNECTED
    )
    
    # Top-K
    st.session_state.top_k = st.slider(
        "Top-K",
        min_value=0,
        max_value=100,
        value=40,
        step=1,
        help="Limits token selection to top K options.",
        disabled=not OLLAMA_CONNECTED
    )
    
    # Max Tokens
    st.session_state.max_tokens = st.slider(
        "Max Response Tokens",
        min_value=50,
        max_value=4096,
        value=512,
        step=50,
        help="Maximum response length.",
        disabled=not OLLAMA_CONNECTED
    )
    
    # RAG Settings
    if st.session_state.rag_enabled:
        st.markdown("---")
        st.subheader("🔍 RAG Settings")
        
        st.session_state.top_k_chunks = st.slider(
            "Number of Context Chunks",
            min_value=1,
            max_value=10,
            value=3,
            step=1,
            help="Number of relevant document chunks to retrieve.",
            disabled=not OLLAMA_CONNECTED
        )
    
    st.markdown("---")
    if OLLAMA_CONNECTED:
        st.success(f"✅ Connected to Ollama")
        st.caption("Ensure you have pulled the required models:\n- Chat model (e.g., llama3:latest)\n- Embedding model (nomic-embed-text:latest)")

# --- Main Chat Interface ---
if not OLLAMA_CONNECTED:
    st.stop()

# Display welcome message if no messages
if not st.session_state.messages:
    st.info("""
    👋 **Welcome to the RAG Chatbot!**
    
    **Getting Started:**
    - Chat normally for general questions
    - Upload documents in the sidebar and enable RAG for document-based Q&A
    - Adjust model parameters to fine-tune responses
    
    **Tips:**
    - Use lower temperature (0.2-0.5) for factual answers
    - Upload multiple documents for comprehensive knowledge
    - Check sources to see which parts of documents were used
    """)

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Show sources if available
        if "sources" in message and message["sources"]:
            with st.expander("📚 View Sources"):
                for i, source in enumerate(message["sources"], 1):
                    st.markdown(f"**Source {i}:**\n{source}\n")

# Chat input
if prompt := st.chat_input("Ask a question...", disabled=not OLLAMA_CONNECTED):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        sources = []
        
        # Prepare messages for Ollama
        messages_for_ollama = []
        
        # RAG: Retrieve relevant context
        if st.session_state.rag_enabled and st.session_state.vector_collection:
            with st.spinner("Searching documents..."):
                relevant_chunks = search_similar_chunks(
                    prompt,
                    st.session_state.vector_collection,
                    top_k=st.session_state.get('top_k_chunks', 3)
                )
                sources = relevant_chunks
                
                if relevant_chunks:
                    # Create context-augmented prompt
                    context = "\n\n".join([f"Document excerpt {i+1}:\n{chunk}" 
                                          for i, chunk in enumerate(relevant_chunks)])
                    
                    system_message = f"""You are a helpful assistant. Answer the user's question based on the following document excerpts. 
If the answer cannot be found in the excerpts, say so clearly.

{context}"""
                    
                    messages_for_ollama.append({"role": "system", "content": system_message})
        
        # Add conversation history
        messages_for_ollama.extend([{"role": m["role"], "content": m["content"]} 
                                   for m in st.session_state.messages])
        
        # Ollama API options
        ollama_options = {
            "temperature": st.session_state.temperature,
            "top_p": st.session_state.top_p,
            "top_k": st.session_state.top_k,
            "num_predict": st.session_state.max_tokens,
        }
        
        try:
            # Stream response
            stream = client.chat(
                model=selected_model,
                messages=messages_for_ollama,
                stream=True,
                options=ollama_options
            )
            
            for chunk in stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    full_response += chunk['message']['content']
                    message_placeholder.markdown(full_response + "▌")
            
            message_placeholder.markdown(full_response)
            
            # Show sources
            if sources:
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(sources, 1):
                        st.markdown(f"**Source {i}:**\n{source}\n")
            
        except ollama.ResponseError as e:
            error_message = f"Ollama Error: {e}"
            st.error(error_message)
            full_response = "An error occurred while generating the response."
        except Exception as e:
            st.error(f"Unexpected error: {e}")
            full_response = "An unexpected error occurred."
        
        # Save assistant response with sources
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_response,
            "sources": sources
        })

# --- Footer ---
st.markdown("---")
st.caption("💡 Tip: Upload documents and enable RAG to have the chatbot answer questions based on your files!")
