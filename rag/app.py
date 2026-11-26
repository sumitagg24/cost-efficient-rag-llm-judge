"""FastAPI application factory for the RAG service."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag.api import routes


def create_app() -> FastAPI:
    app = FastAPI(
        title="Cost-Efficient RAG Application",
        description=(
            "Retrieval-Augmented Generation with ChromaDB, Sentence "
            "Transformers and configurable grounded generation."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(routes.router)

    return app


app = create_app()

__all__ = ["create_app", "app"]
