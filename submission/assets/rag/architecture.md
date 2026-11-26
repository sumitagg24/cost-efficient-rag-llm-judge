# RAG Application Architecture Diagram

```mermaid
flowchart TD
    A[Documents<br/>(PDF/HTML/MD)] --> B[Ingestion Service<br/>load_document + chunk_text]
    B --> C[Embedding Provider<br/>sentence-transformers/all-MiniLM-L6-v2]
    C --> D[Vector Store<br/>ChromaDB Persistent<br/>Cosine Space]
    
    E[User Query] --> F[Retriever<br/>embed_query + search]
    F --> D
    D --> G[Top-K Chunks<br/>with scores]
    G --> H[Grounded Generator<br/>Mock / OpenAI-compatible]
    H --> I[Grounded Answer<br/>+ Citations]
    
    I --> J[Observability<br/>JSONL Query Log]
    
    style A fill:#f9f,stroke:#333
    style I fill:#bbf,stroke:#333
    style J fill:#ff9,stroke:#333
```

## Data Flow Description

1. **Ingestion Pipeline**: Documents (PDF/HTML/Markdown) → Text Extraction → Sentence-aware Chunking → Embedding Generation → ChromaDB Storage
2. **Query Pipeline**: User Query → Query Embedding → ChromaDB Cosine Search → Top-K Chunks → Grounded Generation with Citations
3. **Observability**: Every query logged to JSONL with latency, tokens, errors (no secrets/doc contents)

## Key Components

| Component | Technology | Purpose |
|-----------|------------|---------|
| Document Loader | PyMuPDF, BeautifulSoup4 | PDF/HTML/MD text extraction |
| Chunker | Sentence-aware, overlap | Preserves sentence boundaries |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 | 384-dim, CPU-only, no API key |
| Vector Store | ChromaDB (persistent) | Cosine similarity, metadata filtering |
| Retrieval | Cosine similarity, top-k, threshold | Configurable top-k, relevance threshold |
| Generation | Mock / OpenAI-compatible | Grounded answers with citations |
| Observability | JSONL query log | Latency, tokens, errors (no secrets) |