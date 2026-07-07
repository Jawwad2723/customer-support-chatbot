import os
import pytest
import hmac
import hashlib
import json
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

# Set env var before importing app
os.environ["OPENAI_API_KEY"] = "test-api-key"

from app.main import app, db, settings, chatbot

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_teardown():
    # Clear DB before and after each test
    db.clear()
    yield
    db.clear()

def test_status_endpoint():
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert data["openai_api_key_configured"] is True
    assert data["vector_store_documents"] == 0

def test_ingest_endpoint():
    payload = {
        "title": "Test Doc",
        "text": "This is a company documentation string for testing the API."
    }
    # Mock embedding generator
    with patch("app.retriever.Retriever.get_embedding", return_value=[0.1] * 1536):
        response = client.post("/api/ingest", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert data["total_documents"] > 0
        
        # Verify status counts
        status_resp = client.get("/api/status")
        assert status_resp.json()["vector_store_documents"] > 0

def test_chat_endpoint():
    # Pre-populate DB
    db.add_document("doc1", "Grounded text info.", [1.0, 0.0], {"source": "f1"})
    
    chat_payload = {
        "message": "Find info",
        "history": []
    }
    
    # Mock chatbot client
    mock_openai_client = MagicMock()
    mock_comp = MagicMock()
    mock_comp.choices = [MagicMock(message=MagicMock(content="API grounded response"))]
    mock_openai_client.chat.completions.create.return_value = mock_comp
    
    original_client = chatbot.client
    chatbot.client = mock_openai_client
    try:
        with patch("app.retriever.Retriever.get_embedding", return_value=[1.0, 0.0]):
            response = client.post("/api/chat", json=chat_payload)
            assert response.status_code == 200
            data = response.json()
            assert data["answer"] == "API grounded response"
            assert data["context_used"] is True
            assert data["latency_sec"] > 0
            assert len(data["sources"]) == 1
    finally:
        chatbot.client = original_client

def test_webhook_endpoint_sync():
    # Pre-populate DB
    db.add_document("doc1", "Webhook details.", [1.0, 0.0], {"source": "f1"})
    
    payload = {
        "event": "message.created",
        "sender_id": "cust_123",
        "message": "Hello webhook"
    }
    
    payload_str = json.dumps(payload)
    
    # Compute signature
    sig = hmac.new(
        settings.WEBHOOK_SECRET.encode(),
        payload_str.encode(),
        hashlib.sha256
    ).hexdigest()
    
    headers = {
        "X-Webhook-Signature": sig,
        "Content-Type": "application/json"
    }
    
    # Mock chatbot client
    mock_openai_client = MagicMock()
    mock_comp = MagicMock()
    mock_comp.choices = [MagicMock(message=MagicMock(content="Webhook response message"))]
    mock_openai_client.chat.completions.create.return_value = mock_comp
    
    original_client = chatbot.client
    chatbot.client = mock_openai_client
    try:
        with patch("app.retriever.Retriever.get_embedding", return_value=[1.0, 0.0]):
            response = client.post("/api/webhook", content=payload_str, headers=headers)
            assert response.status_code == 200
            data = response.json()
            assert data["event"] == "message.replied"
            assert data["reply"] == "Webhook response message"
    finally:
        chatbot.client = original_client

def test_webhook_endpoint_invalid_signature():
    payload = {
        "event": "message.created",
        "sender_id": "cust_123",
        "message": "Hello webhook"
    }
    headers = {
        "X-Webhook-Signature": "wrong-signature",
        "Content-Type": "application/json"
    }
    response = client.post("/api/webhook", json=payload, headers=headers)
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid webhook signature."

def test_webhook_endpoint_async():
    payload = {
        "event": "message.created",
        "sender_id": "cust_123",
        "message": "Hello webhook",
        "callback_url": "http://example.com/callback"
    }
    
    # Sign request
    payload_str = json.dumps(payload)
    sig = hmac.new(
        settings.WEBHOOK_SECRET.encode(),
        payload_str.encode(),
        hashlib.sha256
    ).hexdigest()
    
    headers = {
        "X-Webhook-Signature": sig,
        "Content-Type": "application/json"
    }
    
    # Call endpoint - should return status: accepted and process async
    response = client.post("/api/webhook", content=payload_str, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "accepted"
