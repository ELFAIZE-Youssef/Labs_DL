from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import ollama
import PyPDF2
import docx
import chromadb
from chromadb.config import Settings
import io
from pathlib import Path

# --- Configuration ---
OLLAMA_HOST = 'http://localhost:11434'
EMBEDDING_MODEL = 'nomic-embed-text:latest'
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

app = FastAPI(title="RAG Chatbot API")

# CORS pour Flutter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Initialize ---
try:
    client = ollama.Client(host=OLLAMA_HOST)
except Exception as e:
    print(f"Ollama connection error: {e}")

chroma_client = chromadb.Client(Settings(
    anonymized_telemetry=False,
    is_persistent=False
))

# Sessions storage (simple dict - use Redis/DB in production)
sessions = {}

# --- Models ---
class ChatRequest(BaseModel):
    message: str
    session_id: str
    model: str = "llama3:latest"
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 40
    max_tokens: int = 512
    rag_enabled: bool = False
    top_k_chunks: int = 3

class ChatResponse(BaseModel):
    response: str
    sources: Optional[List[str]] = None
    session_id: str

class SessionCreate(BaseModel):
    session_id: str

# --- Helper Functions ---
def extract_text_from_pdf(file_bytes: bytes) -> str:
    pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
    return "\n".join([page.extract_text() for page in pdf_reader.pages])

def extract_text_from_docx(file_bytes: bytes) -> str:
    doc = docx.Document(io.BytesIO(file_bytes))
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode('utf-8')

def chunk_text(text: str) -> List[str]:
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        
        if end < text_length:
            last_period = chunk.rfind('.')
            last_newline = chunk.rfind('\n')
            break_point = max(last_period, last_newline)
            
            if break_point > CHUNK_SIZE * 0.5:
                end = start + break_point + 1
                chunk = text[start:end]
        
        chunks.append(chunk.strip())
        start = end - CHUNK_OVERLAP
    
    return [c for c in chunks if c]

def get_embedding(text: str) -> List[float]:
    try:
        response = client.embeddings(model=EMBEDDING_MODEL, prompt=text)
        return response['embedding']
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding error: {e}")

# --- Endpoints ---
@app.get("/")
def read_root():
    return {"message": "RAG Chatbot API", "status": "running"}

@app.post("/session/create")
def create_session(session: SessionCreate):
    """Create new chat session"""
    sessions[session.session_id] = {
        "messages": [],
        "collection": None,
        "documents": []
    }
    return {"session_id": session.session_id, "status": "created"}

@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Delete session"""
    if session_id in sessions:
        # Delete ChromaDB collection
        if sessions[session_id]["collection"]:
            try:
                chroma_client.delete_collection(name=f"session_{session_id}")
            except:
                pass
        del sessions[session_id]
        return {"status": "deleted"}
    raise HTTPException(status_code=404, detail="Session not found")

@app.post("/documents/upload/{session_id}")
async def upload_documents(
    session_id: str,
    files: List[UploadFile] = File(...)
):
    """Upload and process documents"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    all_chunks = []
    processed_files = []
    
    for file in files:
        try:
            content = await file.read()
            extension = Path(file.filename).suffix.lower()
            
            # Extract text
            if extension == '.pdf':
                text = extract_text_from_pdf(content)
            elif extension == '.docx':
                text = extract_text_from_docx(content)
            elif extension == '.txt':
                text = extract_text_from_txt(content)
            else:
                continue
            
            # Chunk
            chunks = chunk_text(text)
            all_chunks.extend(chunks)
            processed_files.append(file.filename)
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error processing {file.filename}: {e}")
    
    if not all_chunks:
        raise HTTPException(status_code=400, detail="No valid documents processed")
    
    # Create vector store
    collection_name = f"session_{session_id}"
    try:
        chroma_client.delete_collection(name=collection_name)
    except:
        pass
    
    collection = chroma_client.create_collection(name=collection_name)
    
    # Add chunks
    for i, chunk in enumerate(all_chunks):
        embedding = get_embedding(chunk)
        collection.add(
            embeddings=[embedding],
            documents=[chunk],
            ids=[f"chunk_{i}"]
        )
    
    sessions[session_id]["collection"] = collection
    sessions[session_id]["documents"] = processed_files
    
    return {
        "status": "success",
        "files_processed": len(processed_files),
        "chunks_created": len(all_chunks),
        "filenames": processed_files
    }

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Chat endpoint"""
    if request.session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = sessions[request.session_id]
    sources = []
    
    # Add user message
    session["messages"].append({"role": "user", "content": request.message})
    
    # Prepare messages
    messages_for_ollama = []
    
    # RAG context
    if request.rag_enabled and session["collection"]:
        query_embedding = get_embedding(request.message)
        results = session["collection"].query(
            query_embeddings=[query_embedding],
            n_results=request.top_k_chunks
        )
        
        if results['documents']:
            sources = results['documents'][0]
            context = "\n\n".join([f"Document excerpt {i+1}:\n{chunk}" 
                                  for i, chunk in enumerate(sources)])
            
            system_message = f"""You are a helpful assistant. Answer based on these document excerpts. 
If the answer isn't in the excerpts, say so clearly.

{context}"""
            messages_for_ollama.append({"role": "system", "content": system_message})
    
    # Add history
    messages_for_ollama.extend(session["messages"])
    
    # Options
    ollama_options = {
        "temperature": request.temperature,
        "top_p": request.top_p,
        "top_k": request.top_k,
        "num_predict": request.max_tokens,
    }
    
    try:
        # Generate response (non-streaming for API)
        response = client.chat(
            model=request.model,
            messages=messages_for_ollama,
            stream=False,
            options=ollama_options
        )
        
        assistant_message = response['message']['content']
        
        # Save assistant message
        session["messages"].append({"role": "assistant", "content": assistant_message})
        
        return ChatResponse(
            response=assistant_message,
            sources=sources if sources else None,
            session_id=request.session_id
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {e}")

@app.get("/session/{session_id}/history")
def get_history(session_id: str):
    """Get chat history"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {
        "session_id": session_id,
        "messages": sessions[session_id]["messages"],
        "documents": sessions[session_id]["documents"]
    }

@app.delete("/session/{session_id}/clear")
def clear_history(session_id: str):
    """Clear chat history (keep documents)"""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    sessions[session_id]["messages"] = []
    return {"status": "cleared"}

# --- Run ---
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)