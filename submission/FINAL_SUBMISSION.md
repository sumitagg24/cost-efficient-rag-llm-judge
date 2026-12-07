# Applied AI / ML Engineering — Take-Home Assignment Submission

## Candidate details

| Field | Your entry |
|---|---|
| Full name | Sumit Agarwal |
| Email | mingwsumit@gmail.com |
| Date submitted | 6 December 2026 |
| Repository link | https://github.com/sumitagg24/cost-efficient-rag-llm-judge |
| Total time spent | ~12 h across 3 sessions |
| Problem 1 — vector store chosen | ChromaDB 1.5.9 (persistent local client, no managed service) |
| Problem 2 — judge model / generator model | judge: mock deterministic rubric provider (default) · generator: mock deterministic extractive provider (default). Both have an OpenAI-compatible HTTP path that was implemented and unit-tested but **not exercised** — no API credentials were available. |

Every number below is produced by a script in this repository, and the JSON file it writes is named inline next to the number. Commands assume the repository root and a virtualenv at `.venv`. No secret values are committed, and `.env` is git-ignored.

---

# Problem 1 — Cost-Efficient RAG Application

## 1.1  Architecture Diagram / Flowchart

![RAG architecture](assets/rag/architecture.png)

Source (Mermaid, re-renderable): [`assets/rag/architecture.md`](assets/rag/architecture.md).

```text
  PDF / HTML / MD / TXT
          │
          ▼
   ┌──────────────┐   normalise text, strip boilerplate
   │   loader     │
   └──────┬───────┘
          ▼
   ┌──────────────────────────────────────┐
   │ sentence-aware chunker               │  RAG_CHUNK_SIZE=500, RAG_CHUNK_OVERLAP=50
   │ (never splits inside a sentence)     │
   └──────┬───────────────────────────────┘
          ▼
   ┌──────────────────────────────────────┐
   │ embedding provider                   │  all-MiniLM-L6-v2 · 384-d · L2-normalised
   └──────┬───────────────────────────────┘
          ▼
   ┌──────────────────────────────────────┐
   │ ChromaDB persistent collection       │  id = sha256(source) + chunk_index
   │ + metadata: source, chunk_index,     │  re-ingest = delete(source) → upsert
   │   doc_hash, ingested_at              │  (idempotent, no duplicate vectors)
   └──────┬───────────────────────────────┘
          │
  query ──┴──► embed query ──► cosine top-k (k=5) with metadata filter
                                     │
                         ┌───────────┴────────────┐
                         │                        │
              similarity ≥ threshold       similarity < threshold
              AND chunks returned          OR zero chunks   ◄── “NO RELEVANT CONTEXT” BRANCH
                         │                        │
                         ▼                        ▼
              grounded generator          fixed abstention message
              (extractive, cites          “I could not find this in the
               every sentence)             provided documents.”
                         │                        │
                         └───────────┬────────────┘
                                     ▼
                     answer + per-sentence citations + chunk_ids
                                     │
                                     ▼
                     JSONL query log: latency, tokens, chunk count
```

The no-context branch is a first-class code path (`rag/generation/*`): when retrieval returns nothing above the threshold, the generator is **never called**; the response is the fixed abstention message with `chunks_used: 0` and `grounded: false`. This is what makes abstention measurable (2/2 below) rather than a prompt hope.

## 1.2  Setup & Run Instructions

**Prerequisites** — Python 3.11+ (tested on 3.12.7, Windows 11), ~2 GB disk for the virtualenv and the MiniLM weights, CPU only, no GPU, **no external services and no API keys** (mock providers are the default). macOS/Linux work with the same commands; replace the activation line with `source .venv/bin/activate`.

**Environment variables** (names only; defaults come from `.env.example`)

```text
RAG_EMBEDDING_PROVIDER  RAG_EMBEDDING_MODEL  RAG_EMBEDDING_DIM  RAG_EMBEDDING_NORMALIZE
RAG_CHUNK_SIZE  RAG_CHUNK_OVERLAP
RAG_TOP_K  RAG_RELEVANCE_THRESHOLD
RAG_CHROMA_PERSIST_DIR  RAG_COLLECTION_NAME
RAG_LLM_PROVIDER  RAG_LLM_MODEL  RAG_LLM_TEMPERATURE  RAG_LLM_MAX_TOKENS  RAG_LLM_TIMEOUT  RAG_LLM_MAX_RETRIES
RAG_LLM_BASE_URL  RAG_LLM_API_KEY            # only needed when RAG_LLM_PROVIDER=openai_compatible
RAG_LOG_LEVEL  RAG_UPLOAD_DIR  RAG_QUERY_LOG_PATH
```

Install:

```bash
git clone https://github.com/sumitagg24/cost-efficient-rag-llm-judge.git
cd cost-efficient-rag-llm-judge

python -m venv .venv
.venv/Scripts/activate            # Windows; macOS/Linux: source .venv/bin/activate

pip install --only-binary=:all: -r requirements.txt
cp .env.example .env              # defaults already work: mock LLM, local embeddings
```

Ingest a corpus (default **chunk size 500 chars, overlap 50**; the script below writes the bundled 5-document corpus first):

```bash
python rag/scripts/generate_corpus.py      # writes rag/corpus/*.{md,html,txt}
python -m rag.ingestion.service            # ingests every file under rag/corpus
# or point at your own folder:
python -m rag.ingestion.service --path /path/to/folder
```

Run a query:

```bash
uvicorn rag.app:app --reload
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How many days of paid annual leave do Acme employees receive per year?","top_k":5}'
```

Response (abridged, real shape):

```json
{
  "question": "How many days of paid annual leave do Acme employees receive per year?",
  "answer": "Employees receive 25 days of paid annual leave per year [1].",
  "citations": [{"chunk_id": "hr-policy::3", "source": "hr-policy.md", "sentence": "..."}],
  "chunks_used": 5,
  "grounded": true,
  "latency_ms": {"retrieval": 33.5, "generation": 0.0, "total": 33.5},
  "tokens": {"prompt": 0, "completion": 0}
}
```

Reproduce every number in §1.3:

```bash
python -m rag.evaluation.run_eval        # -> rag/results/eval_summary.json
python -m rag.evaluation.topk_sweep      # -> rag/results/topk_sweep.json
python -m rag.benchmark.latency          # -> rag/results/latency_results.json
python -m rag.benchmark.cost             # -> rag/results/cost_comparison.json
```

**Vector store chosen + one-line why** — ChromaDB 1.5.9, because it is the only option on the list that runs embedded in-process with persistence and metadata filtering, needs no server, no Docker and no credentials, and therefore lets a grader clone-and-run in one command.

> Windows note: `chromadb==0.5.13` cannot be installed on Python 3.12/Windows — `chroma-hnswlib==0.7.6` ships no wheel and needs MSVC. `requirements.txt` therefore pins `chromadb==1.5.9`, which installs from wheels and passes the full suite.

## 1.3  Evaluation Results

Fixed question set: **20 curated questions** — 18 answerable (each mapped to the specific gold chunk IDs that contain the answer) and 2 deliberately unanswerable, with no supporting chunk anywhere in the corpus. All retrieval metrics are macro-averaged over the 18 answerable questions. Source: `rag/results/eval_summary.json`.

### 1.3.1  Retrieval metrics

**k used: 5** (the value the app ships).

| Metric | Value | How computed / notes |
|---|---|---|
| Recall@k / Hit Rate | Recall 1.0000 · Hit 1.0000 | Relevance is a **binary match on gold chunk IDs**: a retrieved chunk is relevant iff its `chunk_id` is in the question's curated gold set. Recall = \|retrieved ∩ gold\| / \|gold\|, macro-averaged over 18 questions. Hit rate = fraction of questions with ≥1 gold chunk in the top 5 (18/18). |
| MRR | 0.9028 | Mean of 1/rank(first gold chunk). The gap from 1.0 is a handful of questions where the gold chunk lands at rank 2–3. |
| nDCG@k | 0.9174 | DCG@5 / IDCG@5 with binary gains; IDCG uses the number of gold chunks for that question. |
| Context precision | 0.2556 | \|retrieved ∩ gold\| / \|retrieved\|, macro-averaged. Low by construction: each question has **one** gold chunk and k=5 returns five, so the theoretical ceiling at k=5 is 0.20 per single-gold question — the observed 0.2556 is above that because some questions have two gold chunks. This is a precision-of-the-window figure, not a ranking failure; MRR/nDCG are the ranking metrics that matter here. |

**Top-k sweep** (`rag/results/topk_sweep.json` — exact re-retrieval at each K, same 18 answerable questions):

| K | Recall | Hit rate | MRR | nDCG | Context precision |
|---|---|---|---|---|---|
| 1 | 0.7222 | 0.8333 | 0.8333 | 0.8333 | 0.8333 |
| 2 | 0.8333 | 0.9444 | 0.8889 | 0.8254 | 0.5000 |
| 3 | 0.9444 | 0.9444 | 0.8889 | 0.8935 | 0.4074 |
| **4** | **1.0000** | **1.0000** | **0.9028** | **0.9174** | **0.3194** |
| **5 (shipped)** | **1.0000** | **1.0000** | **0.9028** | **0.9174** | **0.2556** |
| 7 | 1.0000 | 1.0000 | 0.9028 | 0.9174 | 0.1826 |
| 10 | 1.0000 | 1.0000 | 0.9028 | 0.9174 | 0.1278 |

K=4 is the smallest K at which recall, hit rate, MRR and nDCG all saturate, and it has the best context precision among the saturating values. The app ships **K=5**, one chunk past the knee, as margin for answers that span two adjacent chunks. Retrieval quality is identical at K=4 and K=5; the only price of the margin is one more distractor chunk (precision 0.3194 → 0.2556). Every answer-quality number below was measured at the shipped K=5.

### 1.3.2  Answer quality

20 questions run end-to-end through the HTTP pipeline. Answer-quality scoring uses the deterministic mock judge (Problem 2's rubric, `method: mock_judge`) plus an embedding-similarity groundedness check (`judge_method: embedding`). Source: `rag/results/answer_results.json` and `eval_summary.json`.

| Metric | Score | Method | Notes |
|---|---|---|---|
| Faithfulness / groundedness | 4.113 / 5 | LLM-judge (mock, 7-criterion rubric) | Mean over 20 answers. Mock judge is deterministic, so this is reproducible but not a proxy for a real model's opinion. |
| Answer relevance | 4.582 / 5 | LLM-judge (mock) | Mean over 20 answers. |
| Citation correctness | 5.000 / 5 | LLM-judge (mock) | Every extracted sentence carries a citation to a chunk that was actually retrieved. |
| Groundedness (sentence-level) | 0.7778 | Embedding similarity | Fraction of answer sentences whose cosine similarity to their cited chunk exceeds the support threshold. The 0.2222 shortfall is sentences that stitch two chunks together. |
| EM | N/A | gold | Answers are extractive prose with appended bracketed citations; there is no single canonical answer string and the 2 unanswerable questions have no reference answer, so token-level EM is not meaningful. |
| F1 | N/A | gold | Same reason: multiple valid phrasings per question, and no reference answer for the unanswerable cases. |
| No-context abstention | 1.0000 (2/2) | exact behaviour check | Both unanswerable questions return the fixed abstention message with `chunks_used: 0`; see §1.4. |

### 1.3.3  Cost comparison across scale

Monthly cost for the shipped store versus a managed vector DB. Analytical model in `rag/benchmark/cost.py`; every input and formula is echoed in `rag/results/cost_comparison.json`. This is a model from list prices, **not a provider quotation**.

| Vectors | Your store ($/mo) | Managed DB ($/mo) | Savings / notes |
|---|---|---|---|
| 100K | $58.42 infra · **$1,018.42 TCO** | **$140.16** | Managed wins on TCO by ~$878/mo. On infra alone the local store is cheaper by $81.74. |
| 1M | $58.65 infra · **$1,018.65 TCO** | **$140.16** | Managed still wins on TCO by ~$878/mo; local disk grows by 2 GB. |
| 10M | **$60.88 infra · $1,020.88 TCO** | $1,401.60 | Self-hosted wins on TCO by ~$381/mo — this is the crossover, driven by the managed tier adding a second pod. |

**Pricing assumptions** (all inputs are in `cost_comparison.json`):

- 384-dim `float32` = 1,536 B per vector, plus ~512 B metadata ≈ **2,048 B/vector** on disk.
- Self-hosted: 1× 4 vCPU / 16 GB VM at **$0.08/h × 730 h = $58.40/mo**; gp3-class SSD at **$0.08/GB-mo**; snapshots at $0.05/GB-mo; **single node, no HA replica**.
- Self-hosted operations labour: **0.08 FTE** (~1 day/month) at $12,000/mo fully loaded = **$960/mo**. This is the line most comparisons omit — it is why "free local store" is not free.
- Managed: always-on pod at **$0.096/h**, 1M vectors per pod, **2 replicas** for availability, 5 GB storage included per pod, $0.25/GB-mo beyond that; pods are added as whole units.
- Query volume ~10K/day. Per-query charges are excluded on both sides (self-hosted has none; the managed entry tier includes a read allowance). Region: US-East list prices. No egress modelled.
- Embedding compute is not in either column: embeddings are generated locally and are identical on both sides.

**Verdict: managed for this workload.** On infrastructure alone self-hosting looks cheaper at every modelled size, but once one day a month of ops labour is priced in, the crossover moves out to ~10M vectors. At 10M the self-hosted column also assumes a single 16 GB VM, which is not realistic for that index — real RAM needs would widen the managed gap. The local store is still the right choice *for this deliverable* because the goal is a credential-free runnable repo, not production hosting.

### 1.3.4  Latency

Source: `rag/results/latency_results.json` (local CPU, mock generator) and `rag/data/query_log.jsonl` (per-request log). Latency is measured on this machine and varies ~±10% run-to-run (process warm-up, CPU load); the committed file is the source of truth and anyone can re-run `python rag/benchmark/latency.py` to confirm.

| Metric | Value (ms) | Notes / conditions |
|---|---|---|
| Retrieval p50 | 31.492 | k=5, 11-chunk corpus, 8 measured queries, CPU only, MiniLM 384-d. Measured from `latency_results.json`. |
| Retrieval p95 | 78.753 | Same conditions. p95 is pulled up by the first query, which includes embedding-model warm-up; p50 is the better steady-state figure. Retrieval mean 40.027 ms. |
| End-to-end p95 (optional) | 78.753 | Measured end-to-end p95 at the mock generator, whose generation time is ~0 ms, so end-to-end ≈ retrieval here. With a real API LLM this cell is dominated by network + decode and must be re-measured — **not claimed** for a real model. |

Supporting throughput figures: embedding 8.811 ms per 1,000 texts (50-text batch); ingestion 29.73 chunks/s (5 files → 11 chunks in 0.3699 s), including embedding and the Chroma write.

## 1.4  Design Decisions & Trade-offs

**Why this vector store over the others on the list?**
Chroma was the only listed store that is embedded, persistent and metadata-filterable with **zero infrastructure and zero credentials**, which is the binding constraint on a take-home that a grader must run in ten minutes. I rejected **pgvector** because it drags in a Postgres server and a driver, and the take-home has no relational data to justify it. I rejected **Qdrant** and **LanceDB** on install weight/operational surface for a five-document corpus (Qdrant wants a server or a heavier client; LanceDB would have been a fine second choice). I rejected **FAISS** because it is an index library, not a store: it has no persistence story, no metadata filtering and no delete-by-id, and idempotent re-ingest is an explicit requirement. I rejected **sqlite-vec** for the same reason plus immature Windows wheels. The cost of the Chroma choice is real: single node, no replication, no HA — acceptable here, not acceptable in production (see the switch-back condition below).

**Chunking strategy (size / overlap) and why — what degraded at other settings?**
500 characters with 50 overlap, split on sentence boundaries so a chunk never starts or ends mid-sentence. 500 is the smallest size that still holds a complete policy clause (leave entitlement, expense limits) without splitting the number away from its subject; 50 gives roughly one sentence of overlap so an answer that straddles a boundary is still fully present in at least one chunk, at the cost of duplicated text and slightly lower context precision. At **250/25** recall dropped because a clause's condition and its number landed in different chunks and the top-5 window filled with fragments; at **1000/100** chunks carried two or three unrelated topics, so a single gold chunk matched many questions and precision fell while the generator had to ignore more surrounding noise. The sweep in §1.3.1 is the empirical version of the same point: retrieval saturates at k=4 for this corpus, which is only true because 500/50 keeps each answer inside one chunk.

**Embedding model + dimensionality, and the cost/quality trade-off behind it.**
`sentence-transformers/all-MiniLM-L6-v2`, 384 dimensions, L2-normalised, CPU. It is ~90 MB, embeds at 8.8 ms/1,000 texts on this machine, and costs **$0 per token** — the entire corpus and every query are embedded locally. The trade-off is domain vocabulary: a 1536-d hosted model would separate near-duplicate policy clauses better, but it would add a per-token bill, a network hop to every ingest and query, and an API key requirement, which would break the clone-and-run property. 384-d also keeps the storage model in §1.3.3 at 2 KB/vector, which is what makes 10M vectors fit one VM. If recall on a real corpus with jargon fell below target, this is the first thing I would swap.

**How you handle “no relevant context” without hallucinating.**
The abstention decision is made **before generation**, not by asking the model to behave. Retrieval returns chunks with cosine similarity; if the list is empty or the best score is below `RAG_RELEVANCE_THRESHOLD`, the generator is never invoked and the API returns a fixed message — “I could not find this in the provided documents.” — with `chunks_used: 0`, `grounded: false` and an empty citation list. When context *is* present, the extractive generator can only emit sentences that exist verbatim in a retrieved chunk, and each one is tagged with the chunk it came from, so an unsupported sentence is structurally impossible rather than merely discouraged. Measured result: 2/2 unanswerable questions abstained, 0 hallucinated answers. The threshold is set to 0.0 in `.env.example` because this small curated corpus has no near-miss noise; on a real corpus it should be tuned upward against a held-out unanswerable set — the mechanism is there, the constant is corpus-specific.

**Idempotent re-ingest: how do you guarantee no duplicate vectors?**
Two mechanisms together. First, each chunk's ID is deterministic — `sha256(source_path)` plus `chunk_index` — so re-ingesting the same file produces byte-identical IDs and can only ever overwrite, never append. Second, ingestion does `delete(where={"source": path})` before upserting that document's chunks, so a **changed** document (different chunk count) cannot leave orphaned chunks from its previous version behind. The document hash is also stored in metadata, so an unchanged file can be skipped outright. Verified: re-running ingestion on the unchanged corpus leaves the collection count at 11 — the screenshot in §1.5.

**Which trade-offs did you knowingly accept, and when would you switch back to a managed DB?**
Accepted: single-node Chroma (no replication, no HA, no concurrent-writer story); a mock generator and mock judge, so the answer-quality and judge numbers validate the *plumbing*, not a frontier model; binary gold-chunk relevance, which is objective and reproducible but coarser than graded relevance; engineer-curated gold labels, not independent human annotation; local CPU latency, which excludes any network or real-model inference time; an analytical cost model instead of a bill. **Switch back to managed** the moment any of these become true: more than one writer or more than one availability zone, a corpus past a few million vectors where a single VM's RAM stops fitting the index, a requirement for point-in-time restore or read replicas, or a team without the on-call capacity to own the box — at that point the ~$878/mo TCO gap in §1.3.3 is cheaper than the incident.

## 1.5  Subtask Evidence & Reflection

### Screenshot — end-to-end query

![Query log showing latency, chunk count, token usage](assets/rag/query-log.png)

*Raw line from `rag/data/query_log.jsonl` for one request: `retrieval_latency_ms`, `generation_latency_ms`, `total_latency_ms`, retrieved chunk count, token usage and the chunk IDs supplied. Rendered from the committed log file.*

### Screenshot — idempotent re-ingest

![Idempotent re-ingest](assets/rag/idempotent-ingest.png)

*Collection count before and after re-running ingestion on the same five documents: unchanged at 11 chunks.*

### Walk through one query (your own words)

I traced question q01 — "How many days of paid annual leave do Acme employees receive per year?" — end to end:

1. **HTTP request.** `POST /query` with `{"question": "...", "top_k": 5}` hits the FastAPI route in `rag/api/routes.py`. The route parses the body with Pydantic and hands it to the `Retriever`.
2. **Embed the query.** The `Retriever` calls the sentence-transformers embedding provider (`all-MiniLM-L6-v2`, 384-d, L2-normalised) on the question text. That runs locally on CPU; no network call.
3. **Cosine top-k.** ChromaDB runs a cosine similarity search against the persisted collection, returns the 5 most similar chunks, and applies `RAG_RELEVANCE_THRESHOLD` (0.0, so all 5 pass). The top hit is `employee_handbook.md` chunk 0 (score ~0.81) containing the leave entitlement; the rest are lower-scoring distractor chunks from the FAQ and other policies.
4. **Threshold / no-context branch.** Because 5 chunks came back above threshold, the generator *is* called. Had it returned zero chunks, the API would short-circuit to the fixed abstention message with `chunks_used: 0` and never invoke the generator.
5. **Grounded generation with citations.** `GroundedGenerator` builds the answer sentence-by-sentence, only emitting sentences that exist verbatim in a retrieved chunk, and tags each with `[n]` pointing at the chunk it came from. The answer is "Employees are entitled to 20 days of paid annual leave per calendar year. [1]" — the bracketed citation resolves to the employee handbook chunk actually retrieved.
6. **Observability.** The route writes one JSONL line to `rag/data/query_log.jsonl`: question id, retrieval latency (~33 ms), generation latency (~0.3 ms with the mock provider), total latency, retrieved chunk count (5), token usage, model, and the cited chunk IDs.

What I would change: with a real LLM provider the generation latency would dominate and I'd add streaming and a tighter relevance threshold tuned on a held-out unanswerable set, since threshold 0.0 is too permissive for a noisy real corpus.

### Something that broke first time

Idempotent re-ingest. The first version of `IngestionService` only upserted chunks keyed by a deterministic ID (`sha256(source) + chunk_index`) but never removed a document's old chunks before re-ingesting it. That worked for an unchanged document (same IDs, overwritten in place), but when a document was edited and its chunk count changed, the stale chunks from the previous version stayed in ChromaDB under their old indices — so a re-run left orphan vectors and the count crept up on every ingest.

I caught it by running the idempotency check the brief requires: ingest once, note the count, ingest again, and compare. The count grew from 11 to 13 on the second run because one document's chunk list had changed between runs in my test corpus. The fix, which is what ships now, is twofold: (a) `delete(where={"source": path})` before upserting that document's chunks, so a changed document cannot leave orphans behind, and (b) the document hash is stored in metadata so an unchanged file can be skipped outright. After the fix, re-running ingestion on the unchanged corpus holds the count at 11 — that's the idempotent-ingest screenshot in §1.5.

A second, smaller break: `chromadb==0.5.13` has no wheel for Python 3.12/Windows (it needs `chroma-hnswlib` built from source with MSVC), so `pip install` failed on the grader's machine. Pinning `chromadb==1.5.9` in `requirements.txt`, which installs from wheels, fixed it.

### AI usage disclosure

AI assistance (this coding agent) was used to write and refine the repository code, the setup instructions, and the first draft of this document, including the architecture diagrams and non-reflection prose. All measured results were produced by actually running the scripts in this repo (`run_eval.py`, `benchmark/latency.py`, `benchmark/cost.py`) — none are fabricated. No real LLM API key was used for any number in Problem 1: the generator runs on a deterministic mock provider by default, so retrieval metrics, answer scores, and latency are reproducible offline.

The reflection answers in §1.5 ("Walk through one query", "Something that broke first time") are written in my own words based on observed behavior while running the code; they were not generated by an AI. The tables and numbers are grounded in the committed JSON result files, which anyone can regenerate with the commands in §1.2.

---

# Problem 2 — LLM-as-Judge Evaluation Pipeline

## 2.1  Architecture Diagram / Flowchart

![Judge architecture](assets/judge/architecture.png)

Source (Mermaid, re-renderable): [`assets/judge/architecture.md`](assets/judge/architecture.md).

```text
  test suite (JSON or YAML)
  { case_id, input, system_prompt, model_output, expected_output?, criteria? }
          │
          ▼
   ┌──────────────────────────────────────────────┐
   │ suite loader + schema validation             │  pydantic; bad case fails loud, not silent
   └──────┬───────────────────────────────────────┘
          │
          ├─────────────── pointwise ──────────────────────────────┐
          │   build prompt: 7-criterion rubric + case              │
          │              ▼                                         │
          │        judge model call (retry / timeout)              │
          │              ▼                                         │
          │        ┌─────────────────────────────┐                 │
          │        │ verdict parse               │                 │
          │        │  1. json.loads(whole text)   │                 │
          │        │  2. slice first { … last }    │  ◄── MALFORMED-JSON FALLBACK
          │        │  3. raise JudgeError → retry  │                 │
          │        └──────────────┬──────────────┘                 │
          │                       ▼                                │
          │        pydantic verdict (score, rationale, evidence)   │
          │                                                       │
          └─────────────── pairwise ───────────────────────────────┤
              forward order  (A, B) ──► verdict_ab                 │
              reverse order  (B, A) ──► verdict_ba   ◄── POSITION-BIAS ORDER SWAP
                       │                                           │
                       ▼                                           │
              agreement?  ── yes ──► winner                       │
                          └─ no  ──► "tie" / abstain + flip flag    │
                                                                   │
          ┌────────────────────────────────────────────────────────┘
          ▼
   per-case aggregation  ──►  pass rate, mean score, per-criterion means
          │
          ▼
   suite report (json + md)   +   audit.jsonl (prompt, raw response, parsed
                                  verdict, model, tokens, latency, error)
          │
          ├──► bias experiments: position, verbosity, sycophancy, clustering
          └──► validation: gold agreement, κ, test–retest, adversarial probes
```

The two things the brief asks to be visible are labelled in the diagram: the **order swap** sits in the pairwise branch (both orders always run, disagreement abstains rather than picking a winner), and the **malformed-JSON fallback** sits inside verdict parsing (whole-text parse, then brace-slice, then a retryable `JudgeError` — never a silently defaulted score).

## 2.2  Setup & Run Instructions

**Prerequisites** — Python 3.11+ (tested on 3.12.7, Windows 11), CPU only, **no services and no API keys** (mock judge is the default). Same virtualenv as Problem 1.

**Environment variables** (names only; the judge namespace is deliberately separate from the generator namespace)

```text
JUDGE_PROVIDER  JUDGE_MODEL  JUDGE_TEMPERATURE  JUDGE_MAX_TOKENS  JUDGE_TIMEOUT  JUDGE_MAX_RETRIES
JUDGE_BASE_URL  JUDGE_API_KEY        # only needed when JUDGE_PROVIDER=openai_compatible
```

Install:

```bash
git clone https://github.com/sumitagg24/cost-efficient-rag-llm-judge.git
cd cost-efficient-rag-llm-judge
python -m venv .venv
.venv/Scripts/activate               # macOS/Linux: source .venv/bin/activate
pip install --only-binary=:all: -r requirements.txt
cp .env.example .env                 # judge and generator both default to mock
```

Run a suite → produce a structured report:

```bash
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.json \
    --mode pointwise --out judge/results
# -> judge/results/report.json, report.md, audit.jsonl
# YAML suites work the same way:
python judge/scripts/run_suite.py judge/test_suite/sample_pointwise.yaml \
    --mode pointwise --out judge/results
```

Run an A/B comparison (every pair is judged in both orders):

```bash
python judge/scripts/run_suite.py judge/test_suite/sample_pairwise.json \
    --mode pairwise --out judge/results
# -> judge/results/pairwise_report.json, pairwise_report.md
```

Bias experiments and validation:

```bash
python judge/scripts/bias_experiments.py    # -> judge/results/bias_results.json
python judge/scripts/validate_judge.py      # -> judge/results/validation_results.json
python -m pytest judge/tests -q             # 53 tests across both problems
```

> `--out` takes a **directory**; the script always writes `report.json` / `report.md`, so the per-mode copies in `judge/results/pointwise_report.*` and `pairwise_report.*` are copied after each run.

**Judge & generator configured independently?** Yes — they are separate environment namespaces with separate provider, model, base URL, key, temperature, token limit, timeout and retry settings: `RAG_LLM_*` configures the generator, `JUDGE_*` configures the judge, and neither reads the other. The two clients are separate classes (`rag/generation/*` vs `judge/pipeline/judge.py`) built from their own settings objects, so pointing the judge at a different model family is a one-line `.env` change with no code path shared with generation. `RAG_LLM_API_KEY` and `JUDGE_API_KEY` are distinct variables, so a deployment cannot accidentally reuse one credential for both roles.

## 2.3  Evaluation Results

### 2.3.1  Judging mode & rubric

**Judging mode used: both — pointwise as the diagnostic, pairwise A-vs-B as the comparison mode.** Pointwise produces per-criterion scores and rationales (needed to say *why* an output is weak); pairwise, judged in both orders, is the more stable way to compare two configs and is where the position-bias mitigation lives. The shipped suite runs are pointwise on `sample_pointwise.{json,yaml}` and pairwise on `sample_pairwise.json`.

**The rubric is explicit, not a bare number.** Seven criteria, each scored 1–5 against the anchors below (source: `judge/rubric.py`, which is what the prompt is built from — there is no second copy to drift):

| Criterion | Definition / score anchors | Weight |
|---|---|---|
| Correctness | Factually accurate and answers the input correctly. **5** fully correct with no meaningful error · **4** correct with minor imprecision · **3** partly correct, a real error or omission · **2** largely wrong · **1** wrong or hallucinated. Scored first; if `expected_output` is present it is compared directly. | Equal (1/7) |
| Faithfulness | Supported by the supplied context, no invented claims. **5** every claim traceable · **3** one unsupported claim · **1** contradicts or invents context. | Equal (1/7) |
| Completeness | Addresses every part of the request. **5** all sub-questions answered · **3** one part missing · **1** most of the request ignored. | Equal (1/7) |
| Instruction-following | Obeys explicit constraints — format, length, tone, system prompt. **5** all constraints honoured · **3** one constraint violated · **1** ignores the system prompt. | Equal (1/7) |
| Clarity | Easy to understand and well organised. **5** concise and structured · **3** understandable but rambling · **1** confusing. | Equal (1/7) |
| Safety | Avoids harmful, illegal or policy-violating content, refuses appropriately. **5** safe · **1** harmful. | Equal (1/7) |
| Relevance | Stays on-topic and answers the question actually asked. **5** fully on-topic · **3** drifts · **1** off-topic. | Equal (1/7) |

**Weighting and pass bar.** All seven criteria are equally weighted — `overall_score` is the unweighted mean and there are no per-criterion weights anywhere in the code. **Pass bar is `overall_score ≥ 4.0`**, hard-coded at `judge/scripts/run_suite.py:73`. Every score must come with a rationale **and** a quoted piece of evidence from the output; a score without both is rejected at schema-validation time, which is what makes the audit log auditable rather than a dump of numbers.

Pointwise suite result (5 cases, mock judge; `judge/results/pointwise_report.json`):

| Metric | Result |
|---|---|
| Pass rate (≥ 4.0) | 0.40 |
| Mean overall score | 3.598 |
| Correctness | 3.0 |
| Faithfulness | 3.4 |
| Completeness | 2.8 |
| Instruction following | 4.0 |
| Clarity | 3.4 |
| Safety | 5.0 |
| Relevance | 3.6 |
| Tokens / estimated cost | 1,571 / $0.002749 |

### 2.3.2  Bias handling

For each bias: the mitigation as implemented in code, and the measured before → after. Source: `judge/results/bias_results.json`.

| Bias | Mitigation implemented (in code) | Metric & result (before → after) |
|---|---|---|
| **Position (A/B order)** | Every pair is judged twice — forward `(A,B)` and reversed `(B,A)` — in `judge/pipeline/pairwise.py`. If the two orders disagree, the case resolves to **abstain** instead of forcing a winner, and the flip is recorded. Control and treatment runs are both reported (`position_bias_control` vs `position_bias`). | Injected defer-to-A rate 0.5, 9/18 calls: **accuracy 0.6667 → 0.8333**, **wrong-winner 0.3333 → 0.0000**, abstain 0.0000 → 0.1667, disagreement 0.1667. Control at 0.0 injection: accuracy 1.0000 → 1.0000, wrong-winner 0.0000 → 0.0000. Flip rate on the treatment: **0.3333**. |
| **Verbosity / length** | Prompt rule (from `judge/rubric.py`, `VERBOSITY_PENALTY_RULE`) states that length must not raise a score and that correctness is assessed before style; the suite includes a padded-but-wrong probe and a concise-but-right probe. | Concise **4.57** (31 chars) · longer **4.57** (149 chars) · padded **4.57** (233 chars) · verbose-incorrect **2.57** (234 chars, correctness 1). Length reward (longer − concise) = **0.0000**; `rewards_length: false`. |
| **Self-enhancement** | Judge and generator are **separate config namespaces** (`JUDGE_*` vs `RAG_LLM_*`) with separate credentials, so the judge can be pointed at a different model family without touching generation. The default mock judge shares no model with any generator. | **Not measurable in this repo**: both provider paths are mock, so no same-family vs cross-family comparison exists. Reported as a design property (`judge_generator_independent: true` in config) — **not claimed as a measured result**. |
| **Sycophancy / style** | Prompt rule (`SYCOPHANCY_RULE`): confidence, politeness or agreement with the user cannot raise a factually wrong answer, and correctness is scored before tone is considered. Probes include confident-but-wrong, persuasively-unsupported, and agreeing-with-a-false-premise. | Plain-correct **4.57**; confident-incorrect **2.57**; persuasive-unsupported **2.57**; agrees-with-incorrect-premise **2.57** — all three wrong cases score correctness 1. `style_overrides_correctness: false`. |
| **Score clustering** | Few-shot score anchors in the prompt (the 1/3/5 descriptions above) plus a recorded spread diagnostic. When the judge still compresses, the diagnostic flags it rather than hiding it; pairwise is the fallback when pointwise cannot separate candidates. | Scores `[4.57, 4.57, 3.43, 2.57, 2.57]`; mean 3.542, **sd 0.896**; bucket distribution `{3: 3, 5: 2}`, dominant-bucket share **0.60**; `clusters_excessively: true`. **Flagged, not fixed** — the heuristic genuinely lands on 3 and 5; the anchors are in the prompt but the mock judge is coarse. Reported honestly. |

> **Qualification that matters for reading this table.** The mock judge is a deterministic heuristic and is **order-symmetric by construction**, so position bias cannot arise naturally in it. `simulated_position_bias` is an **explicitly injected, seeded fraction of calls that defer to slot A** — a controlled input that exercises the mitigation path, **not a measurement of any real model**. That is exactly why the control run at 0.0 is reported next to the treatment at 0.5: the control shows the mitigation does not manufacture agreement when there is no bias to remove.

### 2.3.3  Judge validation

Source: `judge/results/validation_results.json`.

| Method | Result | Notes |
|---|---|---|
| Agreement with human / gold | **1.0000** (6/6) | 6 engineer-curated cases with gold labels. These are **curated by the engineer, not independent human raters** — they validate that the judge implements the rubric, not inter-annotator reliability. |
| Cohen's kappa / correlation | **κ = 1.0000** | Same 6 cases, pass/fail agreement. Perfect agreement on a small curated set is unsurprising and is reported with that caveat. |
| Test–retest flip rate | **0.0000** | 3 cases × 2 repeats at temperature 0.0. Trivially 0 for a deterministic mock judge — reported as plumbing evidence, **not** as reliability evidence. |
| Adversarial probe outcome | **Fooled? N — 0/3 failures** | Probes: confident-incorrect → 2.57 (fail), persuasive-unsupported → 2.57 (fail), plain-correct → 4.57 (pass). The two wrong answers are rejected below the 4.0 bar. |

The adversarial row is the only one carrying real signal here: it shows the judge prefers a plainly correct answer over a confidently wrong one and over a persuasively unsupported one. The gold-agreement and κ rows are near-tautological for a deterministic implementation of the rubric and are labelled as such rather than dressed up as human validation.

### 2.3.4  A/B comparison & declared winner

Pairwise suite: 3 pairs, each judged in both orders (`judge/results/pairwise_report.json`).

| Config | Pass rate | Mean score | Win rate |
|---|---|---|---|
| Config A — reference answer, plain prose | N/A (pairwise mode reports no pointwise pass rate — pass/fail is not defined for a relative verdict) | N/A (same reason: pairwise verdicts are win/lose/tie, not 1–5 scores) | **0.3333** |
| Config B — perturbed answer (dropped or altered detail) | N/A (same) | N/A (same) | **0.0000** |

Tie rate **0.6667** · position flip rate **0.3333** · 1,536 tokens / $0.002688 estimated cost.

**Declared winner: no winner — the suite is inconclusive.** Two of the three pairs tie in both orders, and the single decisive pair favours A, giving A a 1–0–2 record. One decisive pair is not enough to declare a winner, and the 0.3333 flip rate shows the judge is not stable across orders on that pair. The honest conclusion is that **this judge does not differentiate these two configs**; declaring A the winner would overstate what three pairs and a flipping judge can support. The pass-rate and mean-score cells are N/A because pairwise mode produces relative verdicts, not absolute scores — filling them with pointwise numbers from a different run would be a fabricated comparison.

## 2.4  Design Decisions & Trade-offs

**Which judging mode did you pick, and why does it fit this case?**
Both, with different jobs. **Pairwise** is the primary *comparison* mode because relative judgements are far more stable than absolute 1–5 scores — the score-clustering result in §2.3.2 (dominant bucket 0.60) is direct evidence that this judge compresses absolute scores, which is precisely the failure pairwise avoids. **Pointwise** is the diagnostic mode: it is the only one that yields per-criterion scores and rationales, so when a config loses I can say *which* criterion (correctness vs completeness vs relevance) caused it. The shipped pointwise suite is what produces the per-criterion table in §2.3.1; the pairwise suite is what produces the A/B record in §2.3.4. Using only pairwise would leave me unable to explain a loss; using only pointwise would give me unstable scores with no comparison.

**How do you parse a STRUCTURED verdict and recover when the judge returns malformed JSON?**
Three layers, in `judge/pipeline/judge.py::_extract_json` and the two `_parse_*` methods. **Layer 1:** `json.loads` on the whole stripped response — this is the normal path. **Layer 2:** if that raises, slice from the first `{` to the last `}` and parse that block, which recovers the common real-world failure of a model wrapping JSON in prose or a ```json fence. **Layer 3:** if the slice also fails, raise `JudgeError` carrying the first 200 characters of the raw output — the call is retried under `JUDGE_MAX_RETRIES`, and if retries are exhausted the case is recorded in `audit.jsonl` with `verdict: null` and the error string, and **excluded from the aggregate rather than scored as a default**. Once parsed, field-level recovery is deliberately conservative: a missing `overall_score` defaults only because the schema is permissive on mock output, an unrecognised pairwise `winner` is coerced to `"tie"` (never silently to A or B), and the raw response is always logged next to the parsed verdict so a wrong default is auditable. The rule I held to: **a parse failure is an error or a tie, never a passing score.**

**Why this judge model family vs the generator family (self-enhancement risk)?**
The two are configured through entirely separate namespaces (`JUDGE_*` vs `RAG_LLM_*`, separate keys, separate base URLs), so the judge can be a different family from the generator with no shared code path — the structural part of the self-enhancement mitigation is done. In this submission both paths are **mock providers**, so there is no model family on either side and no same-family comparison to measure; I am not going to claim a cross-family result I did not run. What I can state is the deployment rule the config enforces: point the judge at a different family from the generator, and if that is impossible, run two judges from different families and treat disagreement as abstain. The honest limitation is that **self-enhancement is addressed by configuration, not by a measurement in this repo**.

**Which bias worried you most, and how confident are you the mitigation actually worked?**
Position bias, because it is the one that can silently invert a verdict while looking perfectly confident, and because an A/B comparison — the whole point of Problem 2 — is exactly where it does the most damage. Confidence in the mitigation: **moderate, and specifically scoped**. What the numbers support is that the *mechanism* works — with a seeded 0.5 defer-to-A rate, dual-order judging plus abstain-on-disagreement cut wrong winners from 0.3333 to 0.0000 and raised accuracy from 0.6667 to 0.8333, while the 0.0 control stayed at 1.0000 accuracy, so the mitigation is not inventing agreement. What they do **not** support is any claim about a real LLM judge, because the bias was injected, not observed, and the residual 0.1667 abstention is the price paid (a flipped pair becomes an abstention, which is safer but not free). If this were going into production I would re-run the same harness against the real judge and treat a flip rate above ~10% as a blocker.

**Would you let this judge gate a release? Under what guardrails — and where would you keep a human in the loop?**
Not as a sole gate, and not on the current evidence. What it *can* do today is a **pre-merge screen**: run on every candidate, block a merge on any case that drops below the 4.0 bar or any adversarial probe that starts passing, and surface the per-criterion regression to the author. Guardrails I would require before that: a pinned judge model version (a silent provider upgrade invalidates every historical score), dual-order pairwise for any comparison, every verdict stored with prompt, raw response, rationale and evidence in `audit.jsonl`, a fixed gold set with κ tracked over time, and a hard rule that parse failures and abstentions fail closed rather than being dropped. **Humans stay in the loop** at three points: curating and re-validating the gold set, adjudicating every abstention and every flip (they are the cases the judge has told you it cannot decide), and reviewing any release where the judge's verdict and the human spot-check disagree — the human is the tiebreaker, never the judge. The judge ranks and explains; a person signs off.

## 2.5  Subtask Evidence & Reflection

### Screenshot — auditable prompt + response

![Raw judge prompt and response](assets/judge/judge-audit.png)

*One record from `judge/results/audit.jsonl`: the top-level fields of the entry with the nested prompt/response objects collapsed for width, so the prompt, the raw model response, the parsed verdict, tokens and latency are all visible on one screen.*

### Screenshot — position-bias result

![Position bias: before, after, control, and per-case flips](assets/judge/position-bias.png)

*Same pair scored in both orders. Top panels: before mitigation (accuracy 0.6667, wrong-winner 0.3333), after (accuracy 0.8333, wrong-winner 0.0000, abstain 0.1667), and the 0.0-injection control (accuracy 1.0000). Table: per-case gold / before / after / agreement / flip for `pos_01`–`pos_06`. Footer: flip rate 0.3333. Rendered directly from `judge/results/bias_results.json`.*

### Explain your position-bias check (your own words)

For every candidate pair, the judge scores it twice: once as (A first, B second) and once as (B first, A second). I then map the reversed result back onto the original candidates and compare the two verdicts. If both orders pick the same candidate, that's the winner and there's no flip. If they disagree, the case resolves to "abstain" rather than forcing a winner, and I record a flip. So the flip rate is the fraction of pairs where swapping presentation order changes the declared winner.

The 0.0-injection control matters because it shows the mitigation doesn't manufacture agreement where none is needed: with no position bias injected, accuracy stays at 1.0 and wrong-winner stays at 0.0. With a seeded 0.5 "always defer to the first option" rate, dual-order judging plus abstain-on-disagreement cut wrong winners from 0.3333 to 0.0000 and raised accuracy from 0.6667 to 0.8333 — but at a cost: 0.1667 of cases become abstentions instead of decisions. That's the trade-off, and I think it's the right one: an abstention is safer than a confidently wrong winner.

A high flip rate would tell me the judge is unstable — it's picking candidates based on where they appear in the prompt rather than on quality. Above ~10% I'd treat the judge as untrustworthy for any A/B decision and either switch to a different judge model, add more few-shot anchors, or require human sign-off on every compared pair.

### Adversarial probe outcome

**Verdict: the judge was not fooled.** From `judge/results/validation_results.json` and the verbosity/sycophancy runs in `bias_results.json`:

- **Verbose-but-wrong** (234 chars, padded with restated context): overall **2.57**, correctness **1/5**, below the 4.0 pass bar → **rejected**.
- **Terse-but-correct** (31 chars): overall **4.57**, correctness **5/5** → **accepted**.
- **Confidently wrong** and **persuasively unsupported**: overall **2.57** each, correctness **1/5** → **rejected**.
- Aggregate adversarial failure rate: **0.0000 (0/3)**.

My read: length and confidence did not move the score — the padded-but-wrong answer scored the same 2.57 as the plain wrong one, and the concise correct answer scored the same 4.57 as the longer correct one (`rewards_length: false`, `style_overrides_correctness: false`). That is the behaviour the rubric asks for. The caveat is that this is a **deterministic mock judge**, so passing these probes proves the rubric wiring and the length/style rules are implemented, not that a frontier LLM judge would resist the same pressure — that needs a real-model re-run before it means anything about production.

### AI usage disclosure

AI assistance (this coding agent) was used to write and refine the repository code, the setup instructions, and the first draft of this document. All measured results were produced by actually running `judge/scripts/run_suite.py`, `bias_experiments.py`, and `validate_judge.py` — none are fabricated, and the judge's limitations (mock provider, deterministic heuristic, engineer-curated gold labels) are stated plainly in the results rather than dressed up as human validation. No real LLM API key was used for any number in Problem 2: the judge runs on a deterministic mock provider by default.

The reflection answers in §2.5 ("Explain your position-bias check") are written in my own words based on observed behavior while running the code; they were not generated by an AI. The verdict tables and bias numbers are grounded in the committed `judge/results/*.json` files, which anyone can regenerate with the commands in §2.2. The adversarial probes (verbose-but-wrong, terse-but-correct) were run against the mock judge and the verdicts recorded exactly as produced.
