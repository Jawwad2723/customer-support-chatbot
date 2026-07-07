import os
from typing import List, Dict, Any
from openai import OpenAI
from app.config import settings
from app.database import VectorDB

class Retriever:
    def __init__(self, db: VectorDB):
        self.db = db
        # OpenAI client requires a non-empty key to initialize.
        # If none is set, we use a fallback mock key and enable mock mode.
        api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        self.is_mock = not api_key or api_key.startswith("mock-")
        self.client = OpenAI(api_key=api_key or "mock-key-for-initialization")

    def get_embedding(self, text: str) -> List[float]:
        """Generates embedding using OpenAI API."""
        if self.is_mock:
            # Mock embedding for test mode / dry run (returns 1536-dim vector)
            return [0.0] * 1536
            
        response = self.client.embeddings.create(
            input=[text.replace("\n", " ")],
            model=settings.EMBEDDING_MODEL
        )
        return response.data[0].embedding

    def chunk_text(self, text: str, chunk_size: int = 600, chunk_overlap: int = 100) -> List[str]:
        """Chunks text using a simple sliding window based on character counts."""
        if not text.strip():
            return []
            
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = min(start + chunk_size, text_len)
            chunk = text[start:end]
            chunks.append(chunk)
            
            if end == text_len:
                break
            start += chunk_size - chunk_overlap
            
        return chunks

    def ingest_file(self, file_path: str) -> int:
        """Reads a file, chunks it, generates embeddings, and adds to VectorDB."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        filename = os.path.basename(file_path)
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        chunks = self.chunk_text(content)
        for idx, chunk in enumerate(chunks):
            doc_id = f"{filename}_chunk_{idx}"
            embedding = self.get_embedding(chunk)
            metadata = {
                "source": filename,
                "path": file_path,
                "chunk_index": idx,
                "total_chunks": len(chunks)
            }
            self.db.add_document(doc_id, chunk, embedding, metadata)
            
        self.db.save()
        return len(chunks)

    def ingest_directory(self, directory_path: str) -> int:
        """Ingests all text and markdown files in a directory."""
        if not os.path.exists(directory_path):
            return 0
            
        total_chunks = 0
        for root, _, files in os.walk(directory_path):
            for file in files:
                if file.endswith((".txt", ".md", ".html")):
                    file_path = os.path.join(root, file)
                    try:
                        chunks_added = self.ingest_file(file_path)
                        total_chunks += chunks_added
                    except Exception as e:
                        print(f"Error ingesting {file_path}: {e}")
                        
        return total_chunks

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.3) -> List[Dict[str, Any]]:
        """Retrieves documents relevant to the query."""
        if not self.db.documents:
            return []
            
        query_embedding = self.get_embedding(query)
        results = self.db.search(query_embedding, top_k=top_k)
        
        # Filter by min_score to avoid retrieving irrelevant context
        filtered_results = []
        for doc, score in results:
            if score >= min_score:
                # Include score in metadata or response
                doc_copy = doc.copy()
                doc_copy["score"] = score
                filtered_results.append(doc_copy)
                
        return filtered_results
