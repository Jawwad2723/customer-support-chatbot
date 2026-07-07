import json
import os
from typing import List, Dict, Any, Tuple
import numpy as np

class VectorDB:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.documents: List[Dict[str, Any]] = []
        self.load()

    def add_document(self, doc_id: str, text: str, embedding: List[float], metadata: Dict[str, Any] = None) -> None:
        """Adds or updates a document in the database."""
        # Remove existing if it has the same ID
        self.documents = [doc for doc in self.documents if doc["id"] != doc_id]
        
        self.documents.append({
            "id": doc_id,
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {}
        })

    def search(self, query_embedding: List[float], top_k: int = 3) -> List[Tuple[Dict[str, Any], float]]:
        """
        Performs cosine similarity search using NumPy.
        Returns a list of tuples containing (document, similarity_score).
        """
        if not self.documents:
            return []

        # Convert all embeddings to a 2D numpy array
        doc_embeddings = np.array([doc["embedding"] for doc in self.documents])
        q_emb = np.array(query_embedding)

        # Compute cosine similarity
        # Cosine similarity = (A . B) / (||A|| * ||B||)
        dot_products = np.dot(doc_embeddings, q_emb)
        doc_norms = np.linalg.norm(doc_embeddings, axis=1)
        q_norm = np.linalg.norm(q_emb)

        # Avoid division by zero
        norms = doc_norms * q_norm
        norms[norms == 0] = 1e-10
        
        similarities = dot_products / norms

        # Get indices of top_k sorted in descending order
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            results.append((self.documents[idx], score))

        return results

    def save(self) -> None:
        """Saves documents to a JSON file."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)

    def load(self) -> None:
        """Loads documents from a JSON file if it exists."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, "r", encoding="utf-8") as f:
                    self.documents = json.load(f)
            except Exception:
                self.documents = []

    def clear(self) -> None:
        """Clears all records from the database and saves."""
        self.documents = []
        self.save()
