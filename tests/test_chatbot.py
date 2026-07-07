import os
import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from app.database import VectorDB
from app.retriever import Retriever
from app.chatbot import ChatbotEngine
from app.config import settings

@pytest.fixture(autouse=True)
def mock_env_key():
    with patch.object(settings, 'OPENAI_API_KEY', 'test-openai-api-key-for-unit-testing'):
        yield

@pytest.fixture
def temp_db(tmp_path):
    db_file = tmp_path / "test_db.json"
    return VectorDB(str(db_file))

def test_database_operations(temp_db):
    # Ensure starting empty
    assert len(temp_db.documents) == 0
    
    # Add dummy documents
    emb1 = [1.0, 0.0, 0.0]
    emb2 = [0.0, 1.0, 0.0]
    temp_db.add_document("doc1", "Document 1 Content", emb1, {"source": "f1"})
    temp_db.add_document("doc2", "Document 2 Content", emb2, {"source": "f2"})
    
    assert len(temp_db.documents) == 2
    
    # Save and Load
    temp_db.save()
    
    loaded_db = VectorDB(temp_db.db_path)
    assert len(loaded_db.documents) == 2
    assert loaded_db.documents[0]["id"] == "doc1"
    
    # Search Cosine Similarity
    # Query aligned with emb1 [1, 0, 0]
    results = loaded_db.search([1.0, 0.1, 0.0], top_k=1)
    assert len(results) == 1
    doc, score = results[0]
    assert doc["id"] == "doc1"
    assert score > 0.99  # very close to 1

def test_chunking():
    db = VectorDB("dummy_path")
    retriever = Retriever(db)
    
    text = "Hello world. This is a simple test sentence designed to check if the chunking works correctly."
    # Chunk size 20, overlap 5
    chunks = retriever.chunk_text(text, chunk_size=20, chunk_overlap=5)
    
    assert len(chunks) > 1
    assert all(len(c) <= 20 for c in chunks)
    assert chunks[0].startswith("Hello")

@patch('app.retriever.OpenAI')
def test_retriever_embedding(mock_openai_class):
    # Mocking openai client response
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client
    mock_client.embeddings.create.return_value = MagicMock(
        data=[MagicMock(embedding=[0.1, 0.2, 0.3])]
    )
    
    db = VectorDB("dummy_path")
    retriever = Retriever(db)
    
    emb = retriever.get_embedding("Test text")
    assert emb == [0.1, 0.2, 0.3]
    mock_client.embeddings.create.assert_called_once()

@patch('app.chatbot.OpenAI')
def test_chatbot_grounding(mock_openai_class, temp_db):
    # Mock OpenAI completions
    mock_client = MagicMock()
    mock_openai_class.return_value = mock_client
    
    # Custom completion return
    mock_response = MagicMock()
    mock_response.choices = [MagicMock(message=MagicMock(content="Mocked RAG response"))]
    mock_client.chat.completions.create.return_value = mock_response
    
    # Prepare Vector DB with grounded info
    temp_db.add_document(
        "doc1", 
        "Grounding context: SupportRAG offers subscriptions for $10/mo.", 
        [1.0, 0.0], 
        {"source": "pricing.md"}
    )
    
    retriever = Retriever(temp_db)
    # Stub retriever get_embedding to match doc1 embedding
    retriever.get_embedding = MagicMock(return_value=[1.0, 0.0])
    
    engine = ChatbotEngine(retriever)
    engine.client = mock_client
    
    # Override settings API KEY for testing completions logic branch
    with patch.object(settings, 'OPENAI_API_KEY', 'test-key'):
        response, latency = engine.generate_response("How much does SupportRAG cost?")
        
        assert response["answer"] == "Mocked RAG response"
        assert response["context_used"] is True
        assert len(response["sources"]) == 1
        assert response["sources"][0]["source"] == "pricing.md"
        assert latency > 0
