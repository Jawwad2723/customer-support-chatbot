# AI Customer Support Chatbot (RAG & Webhook)

A production-ready, Python-based AI customer support chatbot leveraging OpenAI's API and Retrieval-Augmented Generation (RAG). It serves responses grounded strictly in company documentation, eliminating hallucinations and keeping response latency around **~1.5s**. It features a modern dark-theme SPA management console and integrates seamlessly via secure, signature-verified webhooks.

## 🚀 Key Features

*   **RAG Grounding Pipeline**: Custom context retrieval pipeline extracting relevant documentation snippets via cosine similarity search prior to generation.
*   **Zero-Dependency Vector Store**: A lightweight vector database utilizing `NumPy` for high-performance vector calculations (sub-millisecond search latency) and JSON for state persistence.
*   **FastAPI Backend**: Clean and asynchronous REST API for serving chat requests and managing documentation.
*   **Secure Webhook Receiver**: Endpoint supporting synchronous and asynchronous webhook events, complete with HMAC-SHA256 signature verification.
*   **Interactive SPA Console**: Beautiful, responsive console to load documents, simulate user chats, inspect RAG metadata (scores, chunks, source docs), and test webhook dispatch workflows.

---

## 🛠️ Tech Stack

*   **Language**: Python 3.9+
*   **Framework**: FastAPI, Uvicorn
*   **AI Services**: OpenAI API (`text-embedding-3-small` and `gpt-4o-mini`)
*   **Vector Engine**: NumPy (Cosine similarity computation)
*   **Testing**: Pytest

---

## 📂 Project Structure

```text
customer-support-chatbot/
├── app/
│   ├── __init__.py
│   ├── config.py          # Environment settings & config manager
│   ├── database.py        # NumPy-based vector store with JSON persistence
│   ├── retriever.py       # Chunking pipeline & OpenAI embedding generator
│   ├── chatbot.py         # Grounding prompt builder & LLM caller
│   ├── main.py            # FastAPI router, webhook executor, and SPA route
│   └── templates/
│       └── index.html     # SPA Dashboard Console (HTML/CSS/JS)
├── data/
│   └── knowledge_base/    # Raw source markdown/text grounding documents
├── tests/
│   ├── __init__.py
│   └── test_chatbot.py    # Pytest unit & integration test suite
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Setup

### 1. Clone & Navigate
Create a virtual environment and activate it:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment
Copy the example environment file and fill in your OpenAI API Key:
```bash
cp .env.example .env
```
Open `.env` and set:
```env
OPENAI_API_KEY=your-actual-api-key-here
```
*Note: If no API key is specified, the system automatically falls back to a **Mock Mode** for visual dry-runs.*

---

## 🖥️ Running the Application

Start the local development server:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Open your browser and navigate to:
👉 **[http://localhost:8000](http://localhost:8000)**

### Ingesting Data
The application automatically scans and indexes any `.md`, `.txt`, or `.html` files placed under `data/knowledge_base/` on startup. 
*   You can also sync the directory live from the SPA UI.
*   Or use the manual text ingestion panel to index text snippets on the fly.

---

## 🔌 API & Webhook Specifications

### 1. Direct Chat Endpoint
*   **Route**: `POST /api/chat`
*   **Payload**:
    ```json
    {
      "message": "What is your refund policy?",
      "history": []
    }
    ```

### 2. Webhook Integration
*   **Route**: `POST /api/webhook`
*   **Headers** (optional): `X-Webhook-Signature` (HMAC-SHA256 hex digest of payload signed with `WEBHOOK_SECRET`)
*   **Delivery Modes**:
    *   **Synchronous**: Returns chatbot response immediately in the HTTP body.
    *   **Asynchronous**: If `callback_url` is supplied, returns `HTTP 200 {"status":"accepted"}` and dispatches the answer via a background thread to the callback URL.

---

## 🧪 Testing

Execute the automated test suite:
```bash
pytest -v
```
This tests document chunking, VectorDB storage, search operations, and mock chatbot retrieval pipelines.
