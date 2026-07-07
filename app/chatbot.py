import time
import os
from typing import List, Dict, Any, Tuple
from openai import OpenAI
from app.config import settings
from app.retriever import Retriever

class ChatbotEngine:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        api_key = settings.OPENAI_API_KEY or os.getenv("OPENAI_API_KEY")
        self.is_mock = not api_key or api_key.startswith("mock-")
        self.client = OpenAI(api_key=api_key or "mock-key-for-initialization")

    def build_system_prompt(self, context_items: List[Dict[str, Any]]) -> str:
        """Constructs the grounding system prompt with context."""
        context_str = ""
        if context_items:
            context_str = "\n\n".join([
                f"Source: {item['metadata'].get('source', 'Unknown')}\nContent: {item['text']}"
                for item in context_items
            ])
        else:
            context_str = "No relevant company documents found."

        system_message = (
            "You are a professional, polite, and efficient AI Customer Support Agent.\n"
            "Your main goal is to assist customers using ONLY the provided company documentation context.\n\n"
            "CRITICAL RULES:\n"
            "1. Answer the customer query strictly based on the provided company documentation context below.\n"
            "2. If the context does not contain the information needed to answer, politely state: "
            "'I'm sorry, but I couldn't find that information in our documentation. Please let me know if I can help with anything else or connect you to a human agent.'\n"
            "3. Do not make up facts, URLs, phone numbers, or use prior knowledge that is not supported by the context.\n"
            "4. Keep answers professional, concise, and helpful.\n\n"
            f"--- COMPANY DOCUMENTATION CONTEXT ---\n{context_str}\n--------------------------------------"
        )
        return system_message

    def generate_response(
        self, 
        query: str, 
        chat_history: List[Dict[str, str]] = None,
        top_k: int = 3
    ) -> Tuple[Dict[str, Any], float]:
        """
        Executes RAG flow: retrieves context, sends chat completion request, and measures latency.
        Returns a tuple of (response_data_dict, latency_seconds).
        """
        start_time = time.time()
        chat_history = chat_history or []

        # 1. Retrieve context
        context_items = self.retriever.retrieve(query, top_k=top_k)
        
        # 2. Build prompts
        system_prompt = self.build_system_prompt(context_items)
        
        messages = [{"role": "system", "content": system_prompt}]
        
        # Append chat history (limiting to last 6 messages to preserve token window)
        for msg in chat_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
            
        # Append new query
        messages.append({"role": "user", "content": query})

        # 3. Call OpenAI LLM
        answer = ""
        if self.is_mock:
            # Mock mode if API key is missing
            answer = "API Key not configured. (Mock response grounded in: " + \
                     ", ".join([c["id"] for c in context_items]) + ")"
        else:
            try:
                response = self.client.chat.completions.create(
                    model=settings.OPENAI_MODEL,
                    messages=messages,
                    temperature=0.0, # low temperature for factual grounding
                    max_tokens=500
                )
                answer = response.choices[0].message.content
            except Exception as e:
                answer = f"An error occurred while generating a response: {str(e)}"

        latency = time.time() - start_time
        
        # Return response data structure and latency
        response_data = {
            "answer": answer,
            "sources": [
                {
                    "source": item["metadata"].get("source"),
                    "score": item.get("score", 0.0),
                    "chunk": item.get("metadata", {}).get("chunk_index", 0)
                }
                for item in context_items
            ],
            "context_used": len(context_items) > 0
        }
        
        return response_data, latency
