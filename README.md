# RAG Chatbot — Chat With Your Own Document

A Retrieval-Augmented Generation (RAG) app: upload a PDF, Word (.docx) or TXT file, ask questions in
plain language, and get answers grounded **only** in that document, with page
citations.

**Live demo:** https://rag-chatbot-rishichamp.onrender.com  
(free tier: the first visit after 15 idle minutes takes about a minute to wake up)

## How it works for a visitor

1. Open the app and click **+ New chat**.
2. Upload **one** PDF, Word (.docx) or TXT file. The chat builds its own search
   index for that file only.
3. Ask questions. Answers come only from that document, with page citations.
4. To use a different document, start a **new chat**. A chat that already has a
   document refuses a second upload.

Every visitor can do this, with no login. Each chat keeps its own document,
index and conversation memory, separate from all other chats and visitors, and
is reachable only by its random, unguessable chat id. Chats live in server
memory: idle chats expire after `CHAT_TTL_MINUTES` (default 120) and everything
resets when the server restarts.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM | Google Gemini (model set by `GEMINI_MODEL`, default `gemini-3.5-flash-lite`) |
| Embeddings | Gemini `gemini-embedding-001` |
| Vector Store | FAISS (one in-memory index per chat) |
| Keyword Search | BM25 |
| Framework | LangChain (core 1.x, community 0.4) |
| API Server + Web page | FastAPI |
| Language | Python 3.11 |
| Hosting | Render (free web service, `render.yaml`) |

## Architecture

```
Uploaded PDF / DOCX / TXT (one per chat)
  ↓
DocumentIngester      (PyPDF / python-docx, read in memory → overlapping chunks;
                       PDF pages joined so sentences survive page breaks)
  ↓
FAISS index           (Gemini embeddings, built for this chat only)
  ↓
Hybrid retrieval      (BM25 40% + FAISS 60% → Reciprocal Rank Fusion)
  ↓
RAGChain              (chat memory + question condensation + Gemini → grounded answer)
  ↓
FastAPI server        (web chat page + REST endpoints)
```

## Key Features

- **One document per chat** — isolated index and memory per chat, for any visitor
- **Hybrid Search** — BM25 keyword + FAISS semantic search, merged with custom RRF
- **Multi-turn Memory** — remembers the last 5 turns of each chat
- **Question Condensation** — rewrites follow-ups as standalone questions
- **Hallucination Prevention** — the LLM may only use the document's context
- **Source Citations** — every answer cites file name and page (PDF) or section (Word)
- **Word files** — paragraphs and tables are read; each heading starts a new section
- **Abuse limits** — file size, document length, uploads and questions per hour
- **Clear errors** — quota, wrong model name or bad key are reported as such

## Run it locally

The same code and the same settings run locally and on Render. Locally they come
from a `.env` file; on Render from the service's **Environment** tab.

### 1. Clone and create a virtual environment (Python 3.11)

```bash
git clone https://github.com/Rishichamp/RAG-Chatbot.git
cd RAG-Chatbot
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add your API key

```bash
# Windows:
copy .env.example .env
# Mac/Linux:
cp .env.example .env
```

Open `.env` and set `GOOGLE_API_KEY=` to your key (free at
https://aistudio.google.com/api-keys). `.env` is git-ignored: never commit it.

Optional check that everything is installed and the key works:

```bash
python backend/test_setup.py
```

### 4. Start the web app

Run this from the project folder (the same command Render uses, with a fixed port):

```bash
uvicorn backend.server:app --reload --port 8000
```

Open http://localhost:8000 for the chat page, or http://localhost:8000/docs for
the interactive API docs.

### Optional: terminal chat over the sample handbook

The terminal chat answers from the documents in `data/sample_docs/` (a sample
company handbook is included). Build its index once, then chat:

```bash
python backend/vectorstore.py
python backend/chat_cli.py
```

## Try it with the sample files

| File | Good questions (expected answer) |
|------|------|
| `data/sample_docs/company_handbook.pdf` | How many days of annual leave? (20) · Can unused leave be carried forward? (yes, up to 10 days) · How much sick leave? (10 days) |
| `data/test_docs/travel_policy.docx` | Daily meal allowance for international trips? (USD 75) · for domestic trips? (USD 40) · When is business class allowed? (flights over 8 hours, with director approval) · Hotel limit in London? (GBP 220) · Company stock price? (not in the document) |

Rebuild the Word file any time with `python backend/create_sample_docx.py`.

## Deploy on Render (free)

`render.yaml` is a Render Blueprint, so Render reads all settings from it.

1. In the Render dashboard: **New → Blueprint** → pick this repo → **Connect**.
2. When asked, paste your key into **GOOGLE_API_KEY** (only there — never in a
   file or a commit).
3. Click **Apply** and wait until the service shows **Live**.

Render runs `pip install -r requirements.txt` and then
`uvicorn backend.server:app --host 0.0.0.0 --port $PORT`. Every push to `main`
redeploys automatically. To change a setting such as `GEMINI_MODEL`, edit it in
the service's **Environment** tab and redeploy.

## Settings (environment variables)

Set them in `.env` locally, or in Render's **Environment** tab.

| Variable | Default | Meaning |
|----------|---------|---------|
| `GOOGLE_API_KEY` | — (required) | Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Chat model. Flash Lite has the largest free quota (15 requests/min, 500/day per project) |
| `LLM_CALL_DELAY_SECONDS` | 12 (Render: 4) | Pause before each Gemini call (free-tier rate limit) |
| `MAX_UPLOAD_MB` | 10 | Largest file accepted |
| `MAX_CHUNKS_PER_DOCUMENT` | 200 | Longest document accepted (≈ 65 pages) |
| `MAX_CHATS` | 100 | Chats kept at once (oldest dropped first) |
| `CHAT_TTL_MINUTES` | 120 | Idle chats expire after this |
| `UPLOADS_PER_HOUR_PER_IP` | 10 | Uploads per visitor address per hour |
| `MESSAGES_PER_HOUR_PER_IP` | 60 | Questions per visitor address per hour |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web chat page |
| GET | `/health` | Health check |
| GET | `/status` | Limits, active chats, and whether an API key is set |
| POST | `/chats` | Start a new chat → `{"chat_id": "..."}` |
| GET | `/chats/{chat_id}` | Chat info: document name and history |
| POST | `/chats/{chat_id}/document` | Upload the chat's one PDF/DOCX/TXT (409 if it already has one) |
| POST | `/chats/{chat_id}/messages` | Ask: `{"question": "..."}` (409 until a document is uploaded) |
| DELETE | `/chats/{chat_id}` | Delete a chat and its index |

## Troubleshooting

| Message | Fix |
|---------|-----|
| `quota is used up (429)` | Free quota is shared by **all keys in the same Google project**. Wait a minute, give this app its own project/key, or pick a model with spare quota (AI Studio → Rate Limit) |
| `model ... was not found (404)` | Set `GEMINI_MODEL` to a model name listed in AI Studio |
| `API key is missing, invalid ... (401/403)` | Create a new key and update `GOOGLE_API_KEY` (`.env` locally, Environment tab on Render) |
| First page load takes ~1 minute on Render | Normal on the free tier: the service was asleep |

## Tests

```bash
pip install pytest httpx
python -m pytest -q tests
```

The tests replace Gemini with fakes, so no API key is needed. GitHub Actions runs
them on every push.

## Project Structure

```
RAG-Chatbot/
├── backend/
│   ├── server.py            # FastAPI server: one document per chat
│   ├── static/index.html    # Web chat page
│   ├── ingester.py          # PDF/DOCX/TXT loading and chunking
│   ├── vectorstore.py       # FAISS index (Gemini embeddings)
│   ├── retriever.py         # BM25 + FAISS hybrid search (RRF)
│   ├── rag_chain.py         # RAG pipeline, memory, error messages
│   ├── chat_cli.py          # Terminal chat over data/sample_docs
│   ├── test_setup.py        # Environment and API key check
│   ├── create_sample_pdf.py # Sample handbook generator
│   └── create_sample_docx.py# Sample Word file generator
├── data/sample_docs/        # Sample handbook (also used by the terminal chat)
├── data/test_docs/          # Sample Word file for testing uploads
├── tests/                   # API tests (no API key needed)
├── .env.example             # Settings template → copy to .env
├── render.yaml              # Render deploy blueprint
├── requirements.txt
└── README.md
```

## Author

**Rishi Singh** — [GitHub](https://github.com/Rishichamp)

## License

MIT — see `LICENSE`.
