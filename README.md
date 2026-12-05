# SkyCity — Indian City Assistant with RAG, Weather & News

SkyCity is an AI assistant for Indian cities and states built with **LangChain**, **Google Gemini**, **ChromaDB**, and **FastAPI**. It combines:
- **Live weather** via OpenWeatherMap (`get_weather`)
- **Latest news** via Tavily Search (`get_news`)
- **Local knowledge (RAG)** from your own `.pdf`, `.txt`, and `.md` documents (`search_city_knowledge`)

---

## How the RAG Pipeline Works (Plain-Language Guide)

RAG (Retrieval-Augmented Generation) lets the AI answer questions from **your own documents** instead of guessing from memory:

1. **Load (`ingest.py`)**: Reads `.pdf` (page by page with `pypdf`), `.txt`, and `.md` files from `data/` and tags each document with metadata (`source` filename, `page` for PDFs, and `location` city/state from the filename).
2. **Split (`ingest.py`)**: Breaks long documents into overlapping chunks (~800 characters, 150-character overlap) with `RecursiveCharacterTextSplitter` so facts aren't cut cleanly in half at boundaries.
3. **Embed (`ingest.py`)**: Sends each chunk to Google's `gemini-embedding-001` model via `langchain-google-genai` to turn text meaning into numeric vectors.
4. **Store (`ingest.py`)**: Saves those vectors and metadata into a local persistent **ChromaDB** database at `./chroma_db` using deterministic chunk IDs (so re-running `ingest.py` updates changes cleanly without duplicates).
5. **Retrieve (`rag.py`)**: When you ask a question, `retrieve(query, k=4)` embeds your question, compares it against stored vectors in `./chroma_db` using cosine similarity, and drops chunks below a similarity threshold so unrelated passages don't leak in.
6. **Generate (`Agents.py`)**: The agent tool `search_city_knowledge` passes only those matching chunks—tagged with `[source: filename, p.X]`—to Gemini, which answers strictly from that context and cites the sources.

---

## Project Structure

```text
GenAI Project_1/
├── data/               # Your .pdf, .txt, and .md knowledge files (5 sample .md files included)
├── chroma_db/          # Persistent local vector database created by ingest.py (gitignored)
├── static/             # Web UI served by FastAPI (index.html, style.css, script.js, bg.jpg)
├── ingest.py           # Load, split, embed, and store documents into ./chroma_db
├── rag.py              # Similarity-threshold retrieval from ./chroma_db
├── Agents.py           # LangChain agent, 3 tools, CLI approval middleware, CLI loop
├── server.py           # FastAPI backend (/api/chat, /api/upload, static hosting)
├── eval_questions.py   # 8-question evaluation suite (knowledge, weather, news, combined)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup

1. **Create and configure `.env`**
   Copy `.env.example` to `.env` and fill in your API keys:
   - `GOOGLE_API_KEY` (Google AI Studio / Gemini API)
   - `WEATHER_API_KEY` (OpenWeatherMap)
   - `TAVILY_API_KEY` (Tavily Search)

2. **Install dependencies into `.venv`**
   Using `uv`:
   ```powershell
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```
   *(Or with pip inside an activated virtual environment: `pip install -r requirements.txt`)*

3. **Add your documents & run ingestion**
   Put `.pdf`, `.txt`, or `.md` files in `data/` (named after the city or state, e.g., `jaipur.md` or `pune_guide.pdf`), then run:
   ```powershell
   .\.venv\Scripts\python.exe ingest.py
   ```
   You can safely re-run `ingest.py` anytime you add, edit, or delete files in `data/`.

---

## Running the Project

### Option 1: Web UI (FastAPI + Uvicorn)
Start the FastAPI server:
```powershell
.\.venv\Scripts\python.exe server.py
```
*(Or with live reload: `.\.venv\Scripts\python.exe -m uvicorn server:app --port 5000 --reload`)*

Then open **`http://127.0.0.1:5000`** in your browser.

### Option 2: Terminal CLI (with human tool-call approval)
```powershell
.\.venv\Scripts\python.exe Agents.py
```

### Option 3: Run the 8-question evaluation script
```powershell
.\.venv\Scripts\python.exe eval_questions.py
```
