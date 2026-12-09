# Rice Disease & Pest Assistant (Hybrid RAG)

A question-answering assistant for rice farmers about crop diseases and pests. Answers come only from trusted documents (ICAR-NRRI, IRRI, state agriculture universities, etc.), using hybrid retrieval (Chroma + BM25), cross-encoder reranking and Gemini. Starting with rice; more crops can be added later.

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
ChromaRetriever         BM25Retriever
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
    (gemini-2.5-flash)
               │
               ▼
    Answer + Source Chunks + Scores
```

---

## Tech Stack

| Component | Library | Why |
|---|---|---|
| Dense retrieval | Chroma | Vector database; stores text + metadata, supports metadata filters |
| Sparse retrieval | BM25 (rank_bm25) | Keyword match, catches exact terms |
| Embedding model | sentence-transformers | CPU-friendly, 80MB, strong quality |
| Reranker | cross-encoder/ms-marco-MiniLM | Joint query-doc scoring, more accurate |
| LLM | Gemini 2.5 Flash (google-genai) | Free tier, fast, good at grounded QA |
| API | FastAPI + uvicorn | Async, auto-docs at /docs |
| UI | HTML/CSS/JS served by FastAPI (farmers) + Streamlit (developer dashboard) | Real website with no build step; Streamlit still shows all scores |
| Storage | SQLite + SQLAlchemy | Zero setup, stores feedback + logs |

---

## Evaluation Results

> Run `python run.py evaluate` to reproduce these on your machine.

| Config | Hit Rate | Recall@K | MRR | Faithfulness | Latency |
|---|---|---|---|---|---|
| dense_only | 0.886 | 0.843 | 0.763 | 0.744 | 14ms |
| sparse_only | 0.914 | 0.886 | 0.747 | 0.742 | 11ms |
| hybrid | 1.000 | 1.000 | 0.868 | 0.790 | 16ms |
| **hybrid+rerank** | **0.943** | **0.886** | **0.862** | **0.831** | **621ms** |

*35 rice QA pairs, top_k=10, top_n=4. Rerank metrics are measured on its top 4 chunks, the others on top 10.*

---

## Project Structure

```
rag_system/
├── src/
│   ├── ingestion/
│   │   ├── models.py          # Chunk dataclass
│   │   ├── chunker.py         # Fixed / Overlap / Semantic chunking
│   │   ├── embedder.py        # EmbeddingModel wrapper
│   │   ├── parser.py          # PDF / Markdown / txt / docx / csv → text + table blocks
│   │   └── pipeline.py        # Ingestion orchestrator (+ sources.csv metadata)
│   ├── retrieval/
│   │   ├── dense.py           # ChromaRetriever
│   │   ├── sparse.py          # BM25Retriever
│   │   ├── hybrid.py          # HybridRetriever (RRF fusion)
│   │   └── topics.py          # Rice disease/pest names used for metadata filtering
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
├── web/                       # Farmer-facing chat website (served at /)
│   ├── index.html
│   ├── style.css
│   └── app.js
├── ui/
│   └── app.py                 # Streamlit developer dashboard (scores, ingest, stats)
├── data/
│   ├── raw/
│   │   ├── Rice-data/         # Source documents (disease/, pest/, regulatory/)
│   │   └── sources.csv        # Catalog: category, publisher, region, ... per file
│   ├── indexes/               # Chroma + BM25 index files (auto-created)
│   └── eval/
│       ├── qa_pairs.json      # Evaluation dataset (35 rice QA pairs)
│       └── results.json       # Evaluation results (auto-created)
├── tests/
│   ├── test_phase1.py         # Chunking, Chroma, BM25, ingestion
│   └── test_phase2.py         # Reranker
├── config.py                  # Pydantic settings (reads .env)
├── run.py                     # CLI entry point
└── requirements.txt
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Parisha-Aggarwal/HybridRAG
cd HybridRAG

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Get a Gemini API key (free)

Go to https://aistudio.google.com/app/apikey and create a key.

```bash
echo "GEMINI_API_KEY=your_key_here" > .env
```

### 3. Run smoke tests

```bash
python run.py test
# All tests should pass — no API key needed for these
```

### 4. Ingest documents

```bash
# Documents live in data/raw/Rice-data/ (.pdf .md .txt .docx .csv)
# and are described in data/raw/sources.csv
python run.py ingest
```

Ingest only processes new or changed files. Each ingested file's fingerprint
(file content + its `sources.csv` row + chunking and embedding settings) is
saved in `data/indexes/ingested.json`, and files with an unchanged fingerprint
are skipped. Use `python run.py ingest --force` to re-ingest everything, e.g.
after changing the parser code. A file deleted from `data/raw` stays in the
index until you run `python run.py clear` and ingest again.

The `skip_pages` column in `sources.csv` keeps content out of the index:
`all` skips the whole file, `1-2` skips those PDF pages. It is used to keep
banned-pesticide lists out of answers. After changing it, re-run
`python run.py ingest`; the changed row is detected automatically.

### 5. Chat

```bash
python run.py chat
```

### 6. Website

```bash
python run.py server
# → http://localhost:8000       (farmer chat website, English / हिंदी)
# → http://localhost:8000/docs  (interactive API)
```

On the website, questions are typed in English. The हिंदी toggle switches the
page text to Hindi and shows each answer translated into Hindi (via `/translate`).

Optional developer dashboard with retrieval scores, an ingest form and
feedback stats (needs the server running, in a second terminal):

```bash
streamlit run ui/app.py
# → http://localhost:8501
```

### 7. Run evaluation

```bash
# Uses data/eval/qa_pairs.json (35 rice QA pairs, retrieval only, no Gemini calls)
python run.py evaluate
# Produces comparison table across 4 retrieval configs
# Results saved to data/eval/results.json
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/ingest` | Add a document (text + optional catalog metadata) |
| POST | `/query` | Ask a question, get answer + sources. `language`: `"en"` (default) or `"hi"` (Hindi question is translated to English for search; answer is in Hindi) |
| POST | `/translate` | Translate an English answer into Hindi (used by the website's हिंदी toggle) |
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
Server startup would take 10+ seconds if all models load at boot. The cross-encoder loads on the first rerank call. Chroma and BM25 indexes load from disk (no re-embedding). Only the bi-encoder loads at startup since every query needs it immediately.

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