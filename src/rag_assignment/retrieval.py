"""Vector-store helpers and retrieval diagnostics."""

from functools import lru_cache

import faiss
import numpy as np
import pandas as pd
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from tqdm import tqdm

from rag_assignment.config import get_settings
from rag_assignment.data import QUESTION_COL, REFERENCE_COL, cited_keys, source_key


def build_faiss_ip(vectors: np.ndarray, chunks: list[Document], embeddings: Embeddings) -> FAISS:
    """FAISS inner-product store from precomputed, L2-normalized vectors (inner product = cosine)."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    ids = [str(i) for i in range(len(chunks))]
    docs = [Document(id=i, page_content=c.page_content, metadata=c.metadata) for i, c in zip(ids, chunks)]
    return FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=InMemoryDocstore(dict(zip(ids, docs))),
        index_to_docstore_id=dict(enumerate(ids)),
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )


@lru_cache
def corpus_keys() -> frozenset[str]:
    """Document numbers present in the corpus."""
    return frozenset(source_key(f.name) for f in get_settings().documents_dir.glob("*.txt"))


def answerable_mask(df: pd.DataFrame) -> pd.Series:
    """True for questions whose cited document is in the corpus; no retriever can find the others."""
    return df[REFERENCE_COL].map(lambda ref: bool(cited_keys(ref) & corpus_keys()))


def retrieval_hits(search: FAISS | BaseRetriever, df: pd.DataFrame, k: int = 5, desc: str | None = None) -> pd.DataFrame:
    """Does the top-k (of a FAISS store or a retriever) contain a chunk of the document the question cites?

    `answerable` is False when none of the cited documents is in the corpus: no retriever can hit those.
    When `df` also has `source` and `chunk_text` columns (questions written from one known chunk), the same is
    measured for that exact chunk: `chunk_hit`, `chunk_first_hit_rank`.
    """

    def retrieve(question: str) -> list[Document]:
        return search.similarity_search(question, k=k) if isinstance(search, FAISS) else search.invoke(question)[:k]

    def first_rank(matches: list[bool]) -> int | None:
        return next((r + 1 for r, match in enumerate(matches) if match), None)

    with_chunk = {"source", "chunk_text"} <= set(df.columns)
    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc or f"Hit@{k}"):
        cited = cited_keys(row[REFERENCE_COL])
        docs = retrieve(row[QUESTION_COL])
        doc_rank = first_rank([source_key(d.metadata.get("source", "")) in cited for d in docs])
        result = {"answerable": bool(cited & corpus_keys()), "hit": doc_rank is not None, "first_hit_rank": doc_rank}
        if with_chunk:
            chunk_rank = first_rank(
                [d.metadata.get("source") == row["source"] and d.page_content == row["chunk_text"] for d in docs]
            )
            result |= {"chunk_hit": chunk_rank is not None, "chunk_first_hit_rank": chunk_rank}
        rows.append(result)
    return pd.DataFrame(rows)
