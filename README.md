# Pathfinder Rules Q&A System (Python)

Python twin of the original Node.js LangGraph project: same Pathfinder-focused reasoning flow, rebuilt with FastAPI, ChromaDB, HuggingFace/OpenAI embeddings, and a WebSocket chat UI. Drop your PDFs into `resources/`, fire up the FastAPI server, and you get a local LangGraph agent that mirrors the node pipeline (vector search → Groq answer generation → validation) while keeping everything in Python. Compared to the Node repo, this variant layers on:

- Persistent ChromaDB vector store (with caching so embeddings rebuild only when PDFs change)
- WebSocket chatbot UI served directly from FastAPI (`GET /`)
- REST + WS APIs for external integrations
- Simplified HuggingFace fallback when no OpenAI key is present

> Original Node implementation lives here: [github.com/BhanukaRC/AI_TASK](https://github.com/BhanukaRC/AI_TASK). This Python version was rapidly developed in Cursor using that repo as the blueprint so both stay aligned conceptually even though the stacks differ.

## Features

- **LangGraph-first pipeline** – state machine identical to the Node graph (diagram below) with checkpoints handled through `langgraph` + `langgraph-checkpoint`
- **FastAPI + WebSocket chat** – serves the SPA-like chatbot over `/`, WebSocket at `/ws`, and REST endpoints under `/api`
- **Persistent ChromaDB** – embeddings land in `chroma_db/` and survive restarts; the cache stores metadata so we only rebuild when PDFs change
- **Embeddings fallback** – OpenAI embeddings when `OPENAI_API_KEY` is set, otherwise HuggingFace `all-MiniLM-L6-v2`
- **Hybrid retrieval** – semantic vector search plus keyword heuristics (matching Node behavior) via `SearchEngine`
- **Progress-aware PDF ingestion** – `pypdf` streaming with log updates instead of loading entire files in memory
- **Moderation + validation** – Groq LLM for answers, separate Groq moderation prompt, retries routed through LangGraph nodes
- **Cost controls** – configurable `max_tokens` (answering) + `moderation_max_tokens` (safety checks) so you can keep Groq spend predictable

## Prerequisites

1. Python 3.9 or higher
2. Create a Groq API key at [Groq Console](https://console.groq.com/keys)
3. (Optional) Create an OpenAI API key for enhanced vector search capabilities

## Installation

### Quick Setup (macOS/Linux)

```bash
cd ai-task-python
./setup.sh         
cp .env.example .env
```

Fill in `.env` with:
```
GROQ_API_KEY=...
OPENAI_API_KEY=...   # optional, HuggingFace runs locally if omitted
```

### Manual Setup

### Manual Setup

1. Navigate to the project directory:
```bash
cd ai-task-python
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate 
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root:
```bash
# Create .env file with your API keys
cat > .env << EOF
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
EOF
```

5. Edit `.env` and add your API keys:
```env
GROQ_API_KEY=your_groq_api_key_here
OPENAI_API_KEY=your_openai_api_key_here  # Optional
```

## Important Note: Resources

**The Pathfinder rulebook PDF is not included in this repository due to copyright restrictions.** Users must obtain their own legal copy of the Pathfinder rulebook and place it in the `resources/` folder to use this system. The `resources/` folder is gitignored to ensure copyrighted materials are not accidentally committed.

## Usage

1. Copy Pathfinder PDFs into `resources/` (you must provide your own legal copy; folder is committed empty but gitignored so your books stay local).

2. Launch the FastAPI server (auto-activates `venv`, runs `uvicorn api:app --reload`):
```bash
./run.sh
```

Alternative (macOS/Windows):
```bash
source venv/bin/activate                   # or venv\Scripts\activate
uvicorn api:app --reload --host 0.0.0.0 --port 8000
# or simply: python main.py
```

3. Visit `http://localhost:8000` to load the chat UI. First boot will:
   - Stream+chunk PDFs with progress logs every 50 pages
   - Build the ChromaDB collection in batches of 50 chunks (with progress output)
   - Initialize LangGraph nodes + Groq clients

4. Send questions via the UI, WebSocket (`ws://localhost:8000/ws`), or REST (`POST /api/query`). Responses include confidence, validation score, and cited sources.

## API Surface

- `GET /api/health` – readiness + LangGraph initialization status
- `POST /api/query` – JSON body `{"query": "..."}` → returns `{answer, confidence, validation_score, success, sources}`
- `WebSocket /ws` – chat channel used by the built-in UI (messages `{"type":"query","message":"..."}`)

## LangGraph Flow

![LangGraph flow](./langgraph-flow.png)

Same diagram as the Node version, but wired into Python functions:

- `validate_user_input` – sanitizes text, runs Groq moderation prompt, short-circuits poison messages
- `check_cache` → `load_pdfs` – reuses cached chunk metadata or streams PDFs with `pypdf`
- `create_vector_store` – constructs/loads ChromaDB, batching embeddings and persisting status to cache
- `search_chunks` – hybrid retrieval (vector + keyword) through `SearchEngine`
- `generate_answer` – Groq `llama-3.3-70b-versatile` (configurable via `settings.groq_model`)
- `validate_response` → `handle_poison_message` – ensures safe output; retries if below quality threshold

State contains only JSON-serializable data (lists/dicts) so LangGraph’s `MemorySaver` checkpointing stays msgpack-friendly.

## Architecture Overview

- `FastAPI app` (`api.py`) – bootstraps everything, serves the WebSocket chat UI, exposes REST + WS endpoints
- `DocumentProcessor` – streams PDFs page-by-page, chunks text via `RecursiveCharacterTextSplitter`, manages cache metadata matching the Node format
- `VectorStoreManager` – configures embeddings (OpenAI or HuggingFace), builds/loads ChromaDB, batches inserts with progress logging
- `SearchEngine` – hybrid retrieval combining vector similarity with keyword scoring
- `graph.py` – LangGraph state machine, lazy Groq/OpenAI imports for Pydantic v2 compatibility, moderation + validation logic
- `run.sh` / `setup.sh` – convenience scripts mirroring Node’s DX (install + dev server)

## Configuration

Key configuration options in `config.py` (can be overridden via environment variables):

- `CHUNK_SIZE`: Size of text chunks (default: 1000)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 200)
- `VECTOR_SEARCH_TOP_K`: Number of vector search results (default: 3)
- `KEYWORD_SEARCH_TOP_K`: Number of keyword search results (default: 3)
- `RESPONSE_VALIDATION_THRESHOLD`: Minimum response quality score (default: 5.0)
- `RETRY_COUNT`: Maximum retry attempts for failed responses (default: 3)
- `GROQ_MODEL`: Groq model to use (default: "llama-3.3-70b-versatile")
- `MAX_TOKENS`: Hard cap for Groq answer generations (default: 800)
- `MODERATION_MAX_TOKENS`: Cap for Groq moderation guardrail generations (default: 16)

## Directory Structure

```
ai-task-python/
├── api.py                 # FastAPI + WebSocket UI
├── config.py              # Pydantic settings, env validation, cost caps
├── document_processor.py  # PDF ingestion, caching, chunking
├── graph.py               # LangGraph nodes + state definition
├── vector_store.py        # ChromaDB manager + embeddings fallback logic
├── search.py              # Hybrid retrieval helper
├── main.py                # uvicorn entry point
├── run.sh / setup.sh      # helper scripts (dev + install)
├── requirements.txt       # deps (LangGraph, LangChain, FastAPI, etc.)
├── cache/                 # json cache (auto-generated)
├── chroma_db/             # Chroma persistence (auto-generated)
└── resources/             # place PDFs here (gitignored)
```

## Use Cases

- **Game Masters** – instant rulings mid-session via browser/mobile
- **Players** – learn mechanics, feats, spell effects without paging manuals
- **Integrations** – point external tools at REST/WebSocket API for automation
- **Knowledge bases** – plug additional PDFs to expand the corpus (module guides, custom rules)

## Troubleshooting

- **No chunks processed** – confirm PDFs exist in `resources/`, check console logs; remove `cache/pdf_cache.json` if metadata mismatch
- **Vector store errors** – delete `chroma_db/` to rebuild; ensure at least one embeddings backend is available (OpenAI or HuggingFace)
- **LLM not initialized** – verify `GROQ_API_KEY` and that `initialize_instances` ran (see startup logs)
- **WebSocket blocked** – confirm port 8000 is free and firewalls/Reverse proxies allow WS traffic

## License

ISC

