# Production-Grade RAG System

A complete Retrieval-Augmented Generation system with hybrid retrieval, cross-encoder reranking, and an evaluation pipeline. Built as a resume-quality ML engineering project.

---

## Architecture

```
User Query
    │
    ▼
EmbeddingModel (all-MiniLM-L6-v2)
    │
    ├──────────────────────┐
    ▼                      ▼
FAISSRetriever          BM25Retriever
(dense vector search)   (keyword search)
    │                      │
    └──────────┬───────────┘
               ▼
       HybridRetriever
       (RRF Fusion)
               │
               ▼
    CrossEncoderReranker          ← Phase 2
    (ms-marco-MiniLM-L-6-v2)
               │
               ▼
         GeminiLLM
    (gemini-1.5-flash)
               │
               ▼
    Answer + Source Chunks + Scores
```

---

## Tech Stack

| Component | Library | Why |
|---|---|---|
| Dense retrieval | FAISS | Industry standard, millisecond search |
| Sparse retrieval | BM25 (rank_bm25) | Keyword match, catches exact terms |
| Embedding model | sentence-transformers | CPU-friendly, 80MB, strong quality |
| Reranker | cross-encoder/ms-marco-MiniLM | Joint query-doc scoring, more accurate |
| LLM | Gemini 2.5 Flash (google-genai) | Free tier, fast, good at grounded QA |
| API | FastAPI + uvicorn | Async, auto-docs at /docs |
| UI | Streamlit | Fast to build, shows all scores |
| Storage | SQLite + SQLAlchemy | Zero setup, stores feedback + logs |

---

## Evaluation Results

> Run `python run.py evaluate` to reproduce these on your machine.

| Config | Hit Rate | Recall@K | MRR | Faithfulness | Latency |
|---|---|---|---|---|---|
| dense_only | — | — | — | — | —ms |
| sparse_only | — | — | — | — | —ms |
| hybrid | — | — | — | — | —ms |
| **hybrid+rerank** | **—** | **—** | **—** | **—** | **—ms** |

*(Fill in your actual numbers after running `python run.py evaluate`)*

---

## Project Structure

```
rag_system/
├── src/
│   ├── ingestion/
│   │   ├── models.py          # Chunk dataclass
│   │   ├── chunker.py         # Fixed / Overlap / Semantic chunking
│   │   ├── embedder.py        # EmbeddingModel wrapper
│   │   └── pipeline.py        # Ingestion orchestrator
        └── parser.py          # To parse different file types -pdf, docx etc
│   ├── retrieval/
│   │   ├── dense.py           # FAISSRetriever
│   │   ├── sparse.py          # BM25Retriever
│   │   └── hybrid.py          # HybridRetriever (RRF fusion)
│   ├── reranking/
│   │   └── cross_encoder.py   # CrossEncoderReranker
│   ├── generation/
│   │   └── gemini_llm.py      # GeminiLLM wrapper + prompt template
│   ├── evaluation/
│   │   ├── metrics.py         # Hit rate, Recall@K, MRR, Faithfulness, Latency
│   │   ├── dataset.py         # QA pair loader
│   │   └── runner.py          # Multi-config comparison runner
│   ├── feedback/
│   │   └── store.py           # SQLite feedback + query logging
│   └── api/
│       └── main.py            # FastAPI routes
├── ui/
│   └── app.py                 # Streamlit frontend
├── data/
│   ├── raw/                   # Source .txt documents
│   ├── indexes/               # FAISS + BM25 index files (auto-created)
│   └── eval/
│       ├── qa_pairs.json      # Evaluation dataset (40 QA pairs)
│       └── results.json       # Evaluation results (auto-created)
├── tests/
│   ├── test_phase1.py         # Chunking, FAISS, BM25, ingestion
│   └── test_phase2.py         # Reranker
├── config.py                  # Pydantic settings (reads .env)
├── run.py                     # CLI entry point
└── requirements.txt
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/yourusername/rag-system.git
cd rag-system

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Get a Gemini API key (free)

Go to https://aistudio.google.com/app/apikey and create a key.

```bash
cp .env.example .env
# Open .env and set: GEMINI_API_KEY=your_key_here
```

### 3. Run smoke tests

```bash
python run.py test
# All tests should pass — no API key needed for these
```

### 4. Ingest documents

```bash
# Add your own .txt files to data/raw/ first
python run.py ingest
```

### 5. Chat

```bash
python run.py chat
```

### 6. Full server + UI (two terminals)

```bash
# Terminal 1
python run.py server
# → http://localhost:8000/docs  (interactive API)

# Terminal 2
streamlit run ui/app.py
# → http://localhost:8501  (chat UI)
```

### 7. Run evaluation

```bash
python run.py evaluate
# Produces comparison table across 4 retrieval configs
# Results saved to data/eval/results.json
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/ingest` | Add a document to the knowledge base |
| POST | `/query` | Ask a question, get answer + sources |
| POST | `/feedback` | Submit thumbs up/down |
| GET | `/stats` | Feedback statistics |
| GET | `/bad-responses` | Review failed responses |
| GET | `/health` | Health check |

Visit `http://localhost:8000/docs` for interactive API documentation.

---

## Key Design Decisions

**Why RRF instead of score normalization?**
Dense cosine scores (0–1) and BM25 scores (unbounded) live in incompatible spaces. Normalizing is fragile — one outlier compresses everything else. RRF uses only ranks, which are scale-invariant. `score = 1/(60 + rank)` works robustly across any corpus without tuning.

**Why a two-stage retrieve-then-rerank pipeline?**
Cross-encoders score (query, chunk) jointly — far more accurate than independent bi-encoder embeddings. But they need one forward pass per chunk. Running them on 100K chunks per query would take minutes. Bi-encoders narrow the field to 10 candidates cheaply; the cross-encoder then picks the best 4 accurately.

**Why lazy-load the reranker model?**
Server startup would take 10+ seconds if all models load at boot. The cross-encoder loads on the first rerank call. FAISS and BM25 indexes load from disk (no re-embedding). Only the bi-encoder loads at startup since every query needs it immediately.

**Why SQLite for feedback?**
Zero configuration, single-file database, trivially replaceable with PostgreSQL later by changing one line in `.env`. Perfect for a portfolio project — demonstrates the architecture without ops overhead.

---

## Chunking Strategies

Three strategies available — set in `.env` or per-request:

| Strategy | How it works | Best for |
|---|---|---|
| `fixed` | Split every N words | Speed, simple corpora |
| `overlap` | N words with M-word overlap between chunks | General use (default) |
| `semantic` | Split at topic boundaries using embedding similarity | High-precision retrieval |

---

## Feedback Loop

Every query is logged to SQLite with its retrieved chunks and latency.
Users can submit thumbs up/down via the UI or `/feedback` endpoint.

Logged failures (`python run.py failures`) show which queries the system
consistently gets wrong — pointing directly to gaps in chunking strategy,
missing documents, or vocabulary mismatch between queries and corpus.

---

## License

MIT
