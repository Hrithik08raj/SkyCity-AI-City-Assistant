# SkyCity — AI City Assistant (RAG, Weather & News)

SkyCity is an AI assistant for Indian cities and states built with **LangChain**, **Google Gemini**, **ChromaDB**, and **FastAPI**. It combines:
- **Local knowledge (RAG)** from your own `.pdf`, `.txt`, and `.md` documents (`search_city_knowledge`)
- **Live weather** via OpenWeatherMap (`get_weather`)
- **Latest news** via Tavily Search (`get_news`)

---

## Key Features

- **Multi-tool AI Agent (`Agents.py`)**: Routes questions to weather, news, local RAG knowledge, or combines all three in one response, with interactive human-approval middleware in CLI mode.
- **Persistent Vector Store (`ingest.py` + `rag.py`)**: Indexes `.pdf`, `.txt`, and `.md` files into `./chroma_db` with deterministic IDs (safe to re-run without duplicates) and cosine-similarity thresholding to filter out irrelevant chunks.
- **FastAPI Web App (`server.py` + `static/`)**:
  - Glassmorphic chat UI with quick city/state lookup (`Weather`, `News`, `Guide`, `All`)
  - **Source chips** under answers showing which documents were cited
  - **Add document** button (`POST /api/upload`) to upload `.pdf`/`.txt`/`.md` files into `data/` and re-index on the fly
  - **Show chunks** toggle to inspect the exact retrieved passages and similarity scores behind each RAG reply

---

## How the RAG Pipeline Works (Plain-Language Guide)

RAG (Retrieval-Augmented Generation) lets the AI answer questions from **your own documents** instead of guessing from memory:

1. **Load (`ingest.py`)**: Reads `.pdf` (page by page with `pypdf`), `.txt`, and `.md` files from `data/` and tags each document with metadata (`source` filename, `page` for PDFs, and `location` city/state from the filename).
2. **Split (`ingest.py`)**: Breaks long documents into overlapping chunks (~800 characters, 150-character overlap) with `RecursiveCharacterTextSplitter` so facts aren't split mid-sentence at chunk boundaries.
3. **Embed (`ingest.py`)**: Sends each chunk to Google's `gemini-embedding-001` model via `langchain-google-genai` to turn text meaning into numeric vectors.
4. **Store (`ingest.py`)**: Saves those vectors and metadata into a local persistent **ChromaDB** database at `./chroma_db` using deterministic chunk IDs (so re-running `ingest.py` updates changes cleanly without duplicates).
5. **Retrieve (`rag.py`)**: When you ask a question, `retrieve(query, k=4)` embeds your question, compares it against stored vectors in `./chroma_db` using cosine similarity, and drops chunks below a similarity threshold (`0.60`) so unrelated passages don't leak in.
6. **Generate (`Agents.py`)**: The agent tool `search_city_knowledge` passes only those matching chunks—tagged with `[source: filename, p.X]`—to Gemini, which answers strictly from that context and cites the sources.

---

## Project Structure

```text
SkyCity-AI-City-Assistant/
├── data/               # Your .pdf, .txt, and .md knowledge files (5 sample .md files included)
├── chroma_db/          # Persistent local vector database created by ingest.py (gitignored)
├── static/             # Web UI served by FastAPI (index.html, style.css, script.js, bg.jpg)
├── ingest.py           # Load, split, embed, and store documents into ./chroma_db
├── rag.py              # Similarity-threshold retrieval from ./chroma_db
├── Agents.py           # LangChain agent, 3 tools, CLI approval middleware, CLI loop
├── server.py           # FastAPI backend (/api/chat, /api/upload, /api/health, static hosting)
├── eval_questions.py   # 8-question evaluation suite (knowledge, weather, news, combined)
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Setup

1. **Clone the repository**
   ```powershell
   git clone https://github.com/Hrithik08raj/SkyCity-AI-City-Assistant.git
   cd SkyCity-AI-City-Assistant
   ```

2. **Create a virtual environment & install dependencies**
   Using `uv`:
   ```powershell
   uv venv .venv
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```
   *(Or with standard Python + `pip`: `python -m venv .venv`, `.\.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`)*

3. **Create and configure `.env`**
   Copy `.env.example` to `.env` and fill in your API keys:
   - `GOOGLE_API_KEY` (Google AI Studio / Gemini API)
   - `WEATHER_API_KEY` (OpenWeatherMap)
   - `TAVILY_API_KEY` (Tavily Search)

4. **Add your documents & run ingestion**
   Put `.pdf`, `.txt`, or `.md` files in `data/` (named after the city or state, e.g., `jaipur.md` or `pune_guide.pdf`), then run:
   ```powershell
   .\.venv\Scripts\python.exe ingest.py
   ```
   You can safely re-run `ingest.py` anytime you add, edit, or delete files in `data/` (or upload directly via **Add document** in the web UI).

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
