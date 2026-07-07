import os
import hmac
import hashlib
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Header, Request, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import httpx

from app.config import settings
from app.database import VectorDB
from app.retriever import Retriever
from app.chatbot import ChatbotEngine

# Initialize FastAPI App
app = FastAPI(
    title="Customer Support RAG Chatbot API",
    description="Python-based AI customer support chatbot using FastAPI, OpenAI, and RAG.",
    version="1.0.0"
)

# Enable CORS for local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Core Services
db = VectorDB(settings.VECTOR_DB_PATH)
retriever = Retriever(db)
chatbot = ChatbotEngine(retriever)

# Pydantic Schemas
class ChatMessage(BaseModel):
    role: str = Field(..., description="'user' or 'assistant'")
    content: str = Field(..., description="Message content")

class ChatRequest(BaseModel):
    message: str = Field(..., description="User query")
    history: List[ChatMessage] = Field(default=[], description="Chat history")

class ChatResponse(BaseModel):
    answer: str
    latency_sec: float
    context_used: bool
    sources: List[Dict[str, Any]]

class WebhookPayload(BaseModel):
    event: str = Field(..., description="Event type, e.g. 'message.created'")
    sender_id: str = Field(..., description="Unique ID of the customer")
    message: str = Field(..., description="The message query")
    callback_url: Optional[str] = Field(None, description="Optional URL to post response back asynchronously")

class IngestRequest(BaseModel):
    text: str = Field(..., description="Document content")
    title: str = Field(..., description="Document title")

# Helper function to verify webhook signature
def verify_webhook_signature(payload_bytes: bytes, signature: str) -> bool:
    if not settings.WEBHOOK_SECRET:
        return True
    expected = hmac.new(
        settings.WEBHOOK_SECRET.encode(),
        payload_bytes,
        hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(expected, signature)

# Startup Ingestion Event
@app.on_event("startup")
async def startup_event():
    # Automatically ingest files if knowledge base folder has documents
    os.makedirs(settings.KNOWLEDGE_BASE_DIR, exist_ok=True)
    count = retriever.ingest_directory(settings.KNOWLEDGE_BASE_DIR)
    print(f"Startup: Loaded {len(db.documents)} chunks from vector store.")
    if count > 0:
        print(f"Startup: Ingested {count} new chunks from {settings.KNOWLEDGE_BASE_DIR}")

# Background worker for async webhook delivery
async def process_async_webhook(payload: WebhookPayload, signature: Optional[str]):
    history_dicts = []
    # Call chatbot engine
    response_data, latency = chatbot.generate_response(payload.message, chat_history=history_dicts)
    
    payload_response = {
        "event": "message.replied",
        "sender_id": payload.sender_id,
        "original_message": payload.message,
        "reply": response_data["answer"],
        "latency_sec": latency,
        "sources": response_data["sources"]
    }
    
    # Post back to callback_url
    headers = {}
    if settings.WEBHOOK_SECRET:
        # Generate signature for response payload
        import json
        resp_bytes = json.dumps(payload_response).encode()
        resp_sig = hmac.new(settings.WEBHOOK_SECRET.encode(), resp_bytes, hashlib.sha256).hexdigest()
        headers["X-Webhook-Signature"] = resp_sig
        
    async with httpx.AsyncClient() as client:
        try:
            await client.post(payload.callback_url, json=payload_response, headers=headers, timeout=10.0)
        except Exception as e:
            print(f"Failed to post to webhook callback_url {payload.callback_url}: {e}")

# API Endpoints
@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """
    Direct Chat Endpoint. Receives message and chat history,
    performs RAG search, queries OpenAI, and returns answer + metadata.
    """
    history_dicts = [{"role": msg.role, "content": msg.content} for msg in request.history]
    response_data, latency = chatbot.generate_response(request.message, chat_history=history_dicts)
    return ChatResponse(
        answer=response_data["answer"],
        latency_sec=latency,
        context_used=response_data["context_used"],
        sources=response_data["sources"]
    )

@app.post("/api/webhook")
async def webhook_endpoint(
    request: Request,
    background_tasks: BackgroundTasks,
    x_webhook_signature: Optional[str] = Header(None)
):
    """
    Webhook Endpoint. Can process requests synchronously or asynchronously.
    Verifies payload signature to ensure authentic request origin.
    """
    body_bytes = await request.body()
    
    # Optional Signature verification
    if x_webhook_signature and not verify_webhook_signature(body_bytes, x_webhook_signature):
        raise HTTPException(status_code=401, detail="Invalid webhook signature.")
        
    try:
        payload = WebhookPayload.model_validate_json(body_bytes)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Invalid payload format: {e}")

    # Async flow: if callback_url is provided
    if payload.callback_url:
        background_tasks.add_task(process_async_webhook, payload, x_webhook_signature)
        return {"status": "accepted", "message": "Processing in background, response will be sent to callback_url."}
    
    # Sync flow: respond immediately
    response_data, latency = chatbot.generate_response(payload.message)
    return {
        "event": "message.replied",
        "sender_id": payload.sender_id,
        "reply": response_data["answer"],
        "latency_sec": latency,
        "sources": response_data["sources"]
    }

@app.post("/api/ingest")
async def ingest_endpoint(request: IngestRequest):
    """
    Manually ingest raw text data into the vector store.
    """
    os.makedirs(settings.KNOWLEDGE_BASE_DIR, exist_ok=True)
    filename = f"{request.title.lower().replace(' ', '_')}.txt"
    file_path = os.path.join(settings.KNOWLEDGE_BASE_DIR, filename)
    
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(request.text)
        
    try:
        chunks_added = retriever.ingest_file(file_path)
        return {
            "status": "success",
            "message": f"Successfully ingested document '{request.title}'. Added {chunks_added} chunks.",
            "total_documents": len(db.documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ingest/sync")
async def sync_knowledge_base():
    """
    Triggers re-ingestion of all documents present in the knowledge base directory.
    """
    try:
        db.clear()
        count = retriever.ingest_directory(settings.KNOWLEDGE_BASE_DIR)
        return {
            "status": "success",
            "message": f"Synchronized knowledge base. Ingested {count} chunks.",
            "total_documents": len(db.documents)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/status")
async def status_endpoint():
    """
    Returns system status, document count, and OpenAI connection readiness.
    """
    api_key_configured = bool(settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY"))
    return {
        "status": "online",
        "openai_api_key_configured": api_key_configured,
        "embedding_model": settings.EMBEDDING_MODEL,
        "chat_model": settings.OPENAI_MODEL,
        "vector_store_documents": len(db.documents),
        "knowledge_base_dir": settings.KNOWLEDGE_BASE_DIR
    }

# SPA Frontend Routes
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    # If the index file doesn't exist, we will create it shortly
    index_path = os.path.join(settings.BASE_DIR, "app", "templates", "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Dashboard file is loading... Please refresh.</h1>")
