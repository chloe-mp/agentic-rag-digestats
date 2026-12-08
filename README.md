# Agentic RAG for Regulatory Compliance

> **A hybrid agentic RAG system built for a French SMB, taken from prototype to production, then measured, debugged and corrected.**

A retrieval-augmented generation system that answers regulatory compliance questions over 8 EU and French texts on fertilizers, digestates and animal by-products (about 520 PDF pages, in French). Built for a French organic fertilizer trader whose sales team needed faster, more reliable answers when checking compliance before signing deals.

This repository documents the full journey: V1 (prototype) → V2 (better retrieval) → V3 (cloud cost refactor) → V4 (corpus, latency and evaluation rework, current).

---

## Live demo

**App:** [rag-digestats.web.app](https://rag-digestats.web.app)
**Password:** available on request via [LinkedIn DM](#connect)

The app scales to zero, so the first question after a quiet period also waits for the models to load. Answers are slow on this setup (4 CPUs, no GPU, free-tier Gemini key): see [Latency](#latency).

---

## Quick stack overview

| Layer | Choice |
|---|---|
| Orchestration | LangGraph (state graph with a planner, a grader, a rewrite loop and a web fallback) |
| LLM | Gemini 3.5 Flash (answers), Gemini 3.5 Flash Lite (planner, grader, rewriter) |
| Corpus preparation | Gemini vision for tables, one chunk per table row, structure-aware splitting |
| Embeddings | BGE-M3 (dense + sparse) |
| Hybrid retrieval | BGE-M3 dense + sparse + BM25, fused with RRF |
| Reranker | `mmarco-mMiniLMv2-L12-H384-v1` (multilingual cross-encoder) on the top 30 candidates |
| Vector store | Qdrant Cloud (managed, free tier) |
| Web fallback | Tavily |
| API | FastAPI, answers streamed over SSE |
| Deployment | Cloud Run (API, scale-to-zero) + Firebase Hosting (chat page) |
| Secrets | Google Secret Manager + dedicated runtime service account |
| CI/CD | GitHub Actions (Ruff, pytest, Docker, Cloud Run, Firebase) |
| Monitoring | Langfuse (per-request tracing) |
| Evaluation | RAGAS with two different judges, judge-free retrieval metrics, answers checked by hand |

---

## Highlights

- **Fixing the corpus beat tuning the model.** Reading tables with a vision model and giving each table row its own chunk took a set of hard questions from 6 to 10 correct answers out of 13.
- **A second judge overturned one of my results.** Gemini saw a faithfulness gain, Claude did not, so I don't claim it. [Evaluation](#evaluation)
- **A metric without any LLM found what the judges missed.** The right page was often dropped *before* the reranker. Changing one setting took hit rate@5 from 54% to 85%.
- **Latency was measured, not guessed.** Two plausible hypotheses were wrong; per-step timing pointed to the reranker. [Latency](#latency)
- **The V2 setup cost €86.72 a month**, mostly for idle compute. [V3](#v3--cloud-cost-refactor) explains the diagnosis by SKU.

---

## Architecture

```
User question
     │
     ▼
[Agent planner]  ← decides: answer directly or call tools
     │              (retrieve_context and/or search_web)
     ▼
[Retrieve]  ← hybrid retrieval: dense + sparse + BM25 + RRF + cross-encoder reranking
     │
     ▼
[Grader]  ← does the retrieved context actually answer the question?
     │
     ├── Relevant ───────────────▶ [Generator] ──▶ Structured answer
     ├── Not relevant (1st try) ─▶ [Rewriter] ──▶ back to agent planner
     └── Not relevant (2nd try) ─▶ [Web search (Tavily)] ──▶ [Generator]
```

Implementation in `assemble_graph.py` (simplified — full routing in the file):

```python
workflow = StateGraph(MessagesState)
workflow.add_node(generate_query_or_respond)        # agent planner
workflow.add_node("retrieve", ToolNode([retrieve_context, search_web]))
workflow.add_node(rewrite_question)
workflow.add_node(generate_answer)
workflow.add_node("search_web", web_search_node)

workflow.add_edge(START, "generate_query_or_respond")
workflow.add_conditional_edges(
    "generate_query_or_respond", tools_condition,
    {"tools": "retrieve", END: END},
)
workflow.add_conditional_edges(
    "retrieve", grade_documents,
    {"generate_answer": "generate_answer",
     "rewrite_question": "rewrite_question",
     "search_web": "search_web"},
)
workflow.add_edge("search_web", "generate_answer")
workflow.add_edge("rewrite_question", "generate_query_or_respond")
workflow.add_edge("generate_answer", END)
```

---

## Retrieval pipeline

```
Query written by the planner
       │
       ├──▶ BGE-M3 dense  (top 30) ─┐
       ├──▶ BGE-M3 sparse (top 30) ─┴─▶ RRF in Qdrant ─┐
       └──▶ BM25 (lexical) ────────────────────────────┤
                                                       ▼
                              [RRF: Reciprocal Rank Fusion]
                                                       │  top 30 candidates
                                                       ▼
                              [Cross-encoder reranking]
                                                       │  duplicates removed
                                                       ▼
                              Top 5 passages → context for the LLM
```

**Why hybrid + reranking, not just dense?**

Regulatory text is full of exact references that semantic similarity handles poorly: *"arrêté du 22 octobre 2020"*, *"CDC DIG"*, *"Règlement (CE) n° 1069/2009"*. Lexical search catches these, dense search catches paraphrases. RRF fuses the rankings without having to normalize scores that live on incompatible scales. The cross-encoder then reads each query/passage pair and keeps the 5 best. Finally, an LLM grader checks whether that context can answer the question, and routes to a rewrite or a web search if not.

**Corpus preparation (`build_chunks.py`)**

`pdfplumber` scrambled the tables of the NF U standards and mixed watermarks into the text. The current pipeline:

1. drops duplicate PDFs and pages with no useful content (covers, tables of contents, bibliographies);
2. has Gemini vision transcribe every page of the NF U standards, and the pages with tables in the other texts (cached, so each page is paid for once);
3. turns each table row into its own chunk, with the table header, and splits the rest by article or paragraph, up to 1500 **characters** with a 200-character overlap;
4. prefixes every chunk with the title of its document.

Each corpus version is indexed into a new Qdrant collection next to the production one. Switching, or rolling back, means changing `QDRANT_COLLECTION` in `service.yaml`.

---

## Evaluation

Two question sets: 50 general questions, and 13 harder ones on the NF U standards, whose answers sit mostly in tables and whose reference answers were checked against the PDFs.

*Before* is the original corpus with `bge-reranker-v2-m3`. *After* is the current corpus with the lighter MiniLM reranker. Both send 10 candidates to the reranker unless stated otherwise.

### 1. Answers read one by one (13 NF U questions)

**6 → 10 correct answers out of 13.**

### 2. RAGAS with two judges

The answers are written by Gemini, so a Gemini judge may favour them. I re-ran the evaluation with Claude Sonnet 5.5 as the judge.

| 50 general questions | Gemini judge: before → after | Claude judge: before → after |
|---|---|---|
| Faithfulness | 0.689 → 0.733 | 0.675 → 0.666 |
| Answer relevancy | 0.816 → 0.864 | 0.813 → 0.856 |
| Context precision | 0.631 → 0.659 | 0.506 → 0.644 |
| Context recall | 0.757 → 0.757 | 0.713 → 0.750 |

| 13 NF U questions | Gemini judge: before → after | Claude judge: before → after |
|---|---|---|
| Faithfulness | 0.631 → 0.712 | 0.630 → 0.645 |
| Answer relevancy | 0.608 → 0.880 | 0.753 → 0.838 |
| Context precision | 0.305 → 0.479 | 0.282 → 0.414 |
| Context recall | 0.615 → 0.846 | 0.538 → 0.846 |

Scores move by about ±0.03 from one run to the next. Both judges agree that retrieval improved clearly on the NF U questions. They disagree on faithfulness, so **I don't claim a faithfulness gain**.

### 3. Retrieval metrics without a judge (13 NF U questions)

`evaluation/retrieval_eval.py` sends the raw question to the retriever and checks whether the verified source page is in the top 5. No LLM involved.

| Configuration | Right page in top 5 | Right document in top 5 |
|---|---|---|
| Before (10 candidates) | 46% | 92% |
| After, 10 candidates | 54% | 85% |
| After, 20 candidates | 77% | 92% |
| **After, 30 candidates (production)** | **85%** | **100%** |

In the current configuration, when the right page is found, it is ranked first. The reranker was doing its job; the right page just wasn't reaching it.

### Limits

- 13 questions is a small set: one question is worth about 8 points.
- The effect of 30 candidates was measured on retrieval only, not yet on the final answers.
- An earlier RAGAS run from April 2026 showed higher scores. I don't compare against it: its setup was not recorded, and context precision was missing for 14 of its 50 questions.

---

## Latency

A single retrieval took around 100 s on Cloud Run. I first suspected fp16 on CPU, then the number of threads; neither changed anything. Timing each step showed the cause: `bge-reranker-v2-m3` needed about 78 s to score 10 passages on 2 CPUs.

| Reranker | CPUs | Candidates | Reranking time |
|---|---|---|---|
| `bge-reranker-v2-m3` | 2 | 10 | ~78 s |
| `mmarco-mMiniLMv2-L12-H384-v1` | 2 | 10 | 12-14 s |
| `mmarco-mMiniLMv2-L12-H384-v1` | 2 | 30 | 28 s (one measurement) |
| `mmarco-mMiniLMv2-L12-H384-v1` (production) | 4 | 30 | 14-17 s (two measurements) |

Going from 10 to 30 candidates found the right page far more often but doubled the reranking time. Moving from 2 to 4 CPUs brought it back close to where it was with 10 candidates.

The models are warmed up at startup, but a cold start still takes more than a minute (76 s measured on 4 CPUs).

The rest is Gemini, and it varies a lot on the free tier, which production currently uses: a full answer took about 3 min in late November (10 candidates, 2 CPUs) and about 34 s on two questions in December (30 candidates, 4 CPUs). Flash Lite took 20 s in November, but its answers were clearly poorer, so I went back to Flash.

---

## Architecture journey: V1 → V4

Each iteration was driven by a different concern.

### V1 — Prototype that worked

**Goal:** prove the system could answer real regulatory questions for the sales team.

| Component | Choice |
|---|---|
| Vector store | ChromaDB |
| Embeddings | multilingual-e5-large |
| Chunking | 800 / 300 overlap |
| Reranker | ms-marco-MiniLM (English-first) |
| Evaluation | Vertex AI Eval + DeepEval |
| Deployment | Cloud Run, container with everything embedded |

**A problem I got wrong:** `multilingual-e5-large` only reads the first 512 tokens of a text, and for a long time I believed it was silently truncating my "800-token" chunks. When I measured the chunks in December 2026, I found that LangChain's splitter counts **characters** by default, not tokens. 800 characters is about 213 tokens, so there was very probably no truncation at all. The V1 code is gone, so I can't confirm it. Lesson: measure chunks with the embedding model's own tokenizer.

### V2 — Production-grade

**Goal:** harden retrieval quality, professionalize the codebase.

| Component | V1 | V2 | Why |
|---|---|---|---|
| Vector store | ChromaDB | **Qdrant** | Native dense + sparse storage, advanced metadata filtering, cleaner API for hybrid search |
| Embeddings | e5-large (512 tokens) | **BGE-M3** (8192 tokens) | Dense + sparse from a single model, so hybrid search needs only one encoding pass; strong in French |
| Chunking | 800 / 300 (37% overlap) | **1500 / 200 characters** (13% overlap) | Keeps more of each regulatory article together (median of about 350 BGE-M3 tokens per chunk); less overlap, to limit near-duplicates (an assumption, never measured) |
| Reranker | ms-marco-MiniLM | **bge-reranker-v2-m3** | Multilingual, same family as the embedder |
| Evaluation | Vertex AI + DeepEval | **RAGAS** | Standardized RAG metrics (faithfulness, relevancy, context precision/recall), widely used |
| Linting / tests | None | **Ruff + graph compile tests** | CI-enforced quality |

V2 was in production and monitored with Langfuse. **It also cost €86.72/month**, which was the trigger for V3.

### V3 — Cloud cost refactor

**Goal:** make the production deployment sustainable and architecturally clean.

This wasn't a model or retrieval change. It was a **cost and cloud architecture refactor** triggered by a billing analysis.

**Diagnosis (April 2026 bill, by SKU — not by service):**

| SKU | €/month | Root cause |
|---|---|---|
| Cloud Run Min Instance Memory | 41.01 | `min-instances=1` (forced by 2-5min cold start) |
| Artifact Registry Storage | 13.15 | 207 GB of accumulated Docker images (115 versions) |
| Cloud Run Min Instance CPU | 10.26 | Same idle compute issue |
| Gemini API | 12.00 | Actual usage (acceptable) |
| TVA + misc | ~10.00 | Proportional |
| **Total** | **86.72** | |

**The anti-pattern:** I had embedded BGE-M3 (2.3 GB) + the Qdrant index (SQLite) + 10 PDFs **inside the Cloud Run container** itself. Cloud Run is designed for stateless, lightweight, scale-to-zero workloads. By stuffing state into the container, I'd made cold starts unbearable (2-5 min to load BGE-M3 + scan the index), which forced `min-instances=1` and meant **paying for idle compute 24/7**. About 60% of the bill was just keeping a warm instance for an app used ~65 times per day.

**Four architectural decisions:**

1. **Decouple data from code.** Index migrated to Qdrant Cloud (free tier) and PDFs taken out of the image. Indexing is separate from the runtime: a new corpus no longer means rebuilding the index into the container.

2. **Activate scale-to-zero.** `min-instances=0`, with a slower first request accepted for this volume.

3. **Properly secure secrets.** Migration to Google Secret Manager (instead of plain env vars in `service.yaml`). Dedicated runtime Service Account `agentic-rag-runtime@...` (least privilege) instead of the default compute SA. Lazy initialization of the Qdrant client (`if URL and KEY: connect; else: warn`) so CI tests run without exposing secrets to the pipeline.

4. **Optimize artifact lifecycle.** Cleanup policy on Artifact Registry (keep 5 most recent). Trimmed `.dockerignore`. Git repo cleaned of data artifacts. Consolidated GCP projects (Gemini API key moved from the auto-created `Default Gemini Project` into `rag-digestats` — single billing, unified IAM).

**What changed:**

| | V2 (April 2026) | Now (December 2026) |
|---|---|---|
| Minimum instances | 1 (billed 24/7) | 0 |
| Artifact Registry storage | 207 GB | 15 GB |
| Index and PDFs | Inside the image | Qdrant Cloud |
| Secrets | Compute SA + env vars | Dedicated SA + Secret Manager |

**What did not change:** the image is still large (5.2 GB in the registry), because BGE-M3 and two rerankers are baked in so that the container starts without downloading them. A full CI/CD run takes 14 to 22 minutes.

### V4 — Corpus, latency and evaluation rework (November-December 2026)

**Goal:** get the app working again after an outage, then fix the answers that were wrong.

- **Outage.** The prepaid Gemini credits ran out, then the Gemini 2.5 Flash Lite model stopped being available to the account. The app hid the real errors, so the first fix was full error logging, then the move to Gemini 3.5.
- **Agent bugs found in Langfuse traces.** After a rewrite, the planner could answer without searching again, and the original question was lost. It must now call a tool once a search has been made in the turn, and the final answer always addresses the original question.
- **Corpus v2**, described in [Retrieval pipeline](#retrieval-pipeline).
- **Lighter reranker, then 30 candidates**, described in [Latency](#latency) and [Evaluation](#evaluation).
- **Separate evaluation key.** My own RAGAS runs used up the production Gemini credits and took the app down. `hf_job.sh` now refuses to run an evaluation without a dedicated key file.
- **Firebase Hosting for the page.** The page calls the Cloud Run API directly, with CORS limited to the Firebase origins, because Firebase rewrites time out after 60 s.

**Tried and not kept:** a third corpus format, with table rows written as "column: value", did not beat v2.

---

## What I'd do next

- **Run the full agent evaluation with 30 candidates**, to see whether better retrieval also means better answers.
- **Grow the NF U question set** beyond 13 questions.
- **Compare chunk sizes.** 1500 characters has never been tested against alternatives.
- **Cut latency further**, for example with a GPU or a hosted reranker.
- **Evaluate production traffic continuously** from the Langfuse traces.

---

## Run locally

```bash
# Clone
git clone https://github.com/chloe-mp/agentic-rag-digestats.git
cd agentic-rag-digestats

# Environment (Python 3.12, same as the Docker image)
uv venv --python 3.12 .venv && source .venv/bin/activate
# requirements.txt is the Linux lock of the Cloud Run image (torch+cpu).
# On macOS, the override swaps torch for the PyPI macOS build.
# Linux
uv pip install -r requirements.txt --index-strategy unsafe-best-match
# macOS
uv pip install -r requirements.txt --index-strategy unsafe-best-match --override overrides-macos.txt

# Required env vars
export GOOGLE_API_KEY=...
export TAVILY_API_KEY=...
export QDRANT_URL=...        # your Qdrant Cloud cluster
export QDRANT_API_KEY=...
export LANGFUSE_PUBLIC_KEY=...
export LANGFUSE_SECRET_KEY=...
export APP_PASSWORD=...

# Put your PDFs in docs/ and list them in DOCS (build_chunks.py): they are not in this repo.
# Index them into a NEW Qdrant collection (never overwrites one)
python build_chunks.py            # PDFs → chunks.jsonl (Gemini vision for tables, cached in parsed/)
./hf_job.sh index <collection>    # BGE-M3 embeddings on a rented GPU (HF Jobs)
export QDRANT_COLLECTION=<collection>

# Same retrieval settings as production (the code defaults differ)
export RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
export RERANK_CANDIDATES=30

# Evaluate before switching
./hf_job.sh retrieval <collection>   # hit rate@5 and MRR, no LLM
./hf_job.sh eval <collection>        # RAGAS, needs a dedicated key in .env.eval.local

# Run
uvicorn app:app --reload --port 8080
```

`hf_job.sh` reads its keys from `.env` and uses my own Hugging Face bucket: change `BUCKET` to yours. The chat page calls the production API: to use it with a local server, change `API_URL` in `static/index.html`.

Deployment is described in [DEPLOY.md](DEPLOY.md) (in French).

---

## Repository structure

```
.
├── app.py                   # FastAPI entry: auth, SSE streaming, CORS, Langfuse callback
├── assemble_graph.py        # LangGraph state graph assembly
├── query_pipeline.py        # Planner: direct answer or tool calls
├── document_grader.py       # Does the retrieved context answer the question?
├── rewrite_question.py      # Question reformulation for retrieval
├── generate_answer.py       # Final answer generation
├── web_tool.py              # Tavily fallback (web search)
├── models.py                # Shared Gemini instances
├── build_chunks.py          # Corpus preparation: PDFs → chunks.jsonl
├── index_chunks.py          # chunks.jsonl → new Qdrant collection
├── indexing_pipeline.py     # Hybrid retrieval and reranking (runtime)
├── hf_job.sh                # Indexing and evaluation on a rented GPU (HF Jobs)
├── static/index.html        # Chat UI (Firebase Hosting)
├── evaluation/              # RAGAS and judge-free evaluation, question sets
├── tests/                   # API, graph and corpus tests
├── service.yaml             # Cloud Run config (production settings)
├── firebase.json            # Firebase Hosting config
├── Dockerfile
├── requirements.txt
└── .github/workflows/deploy.yml
```

---

## <a id="connect"></a>Connect with me

I'm an AI engineer (NLP, LLMs, agents) looking for a permanent position (CDI) in Paris.

- LinkedIn: [linkedin.com/in/chloe-petridis](https://linkedin.com/in/chloe-petridis/)
- Email: chloe.petridis@gmail.com

Happy to share the demo password, walk through any technical decision, or discuss how this approach could apply to your domain.

---

*Documentation up to date as of December 2026.*

---

## Acknowledgments

The laws and regulations come from Légifrance and EUR-Lex. The NF U standards
are published by AFNOR under copyright; the PDFs are not in this repository. Built
alongside ongoing research on multi-agent systems and agentic AI ([ECAI 2025](https://hal.science/hal-05350815v1)).

---

*Made by [Chloé Petridis](https://github.com/chloe-mp) — happy to discuss
hybrid retrieval, RAG evaluation methodology, or LangGraph design tradeoffs.*
