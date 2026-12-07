"""Sentence-embedding model used for retrieval and for the cosine-similarity metric."""

import torch
from langchain_huggingface import HuggingFaceEmbeddings

from rag_assignment.config import get_settings


def get_embeddings(model_name: str | None = None, device: str | None = None) -> HuggingFaceEmbeddings:
    """Load a HuggingFace embedding model; defaults come from Settings."""
    settings = get_settings()
    device = device or settings.embedding_device or ("cuda" if torch.cuda.is_available() else "cpu")
    return HuggingFaceEmbeddings(
        model_name=model_name or settings.embedding_model,
        model_kwargs={"device": device},
    )
