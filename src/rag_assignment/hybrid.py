"""Hybrid retrieval: BM25 (lexical) + a dense FAISS store, fused with Reciprocal Rank Fusion.

BM25 is built over the FAISS store's own chunks, so position i in BM25 is vector i in FAISS and both retrievers
search exactly the same chunks.
"""

import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

import bm25s
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from tqdm import tqdm

# Document numbers such as "50/2024/tt-nhnn" stay one token; everything else splits into syllables / numbers.
TOKEN_PATTERN = re.compile(r"\d+(?:/[\w-]+)+|\w+")


def tokenize(text: str) -> list[str]:
    """Lower-cased Vietnamese syllables. NFC so that questions and corpus encode accents the same way."""
    return TOKEN_PATTERN.findall(unicodedata.normalize("NFC", text).lower())


def faiss_documents(vectorstore: FAISS) -> list[Document]:
    """The chunks of a FAISS store, in index order (item i is FAISS vector i)."""
    return [vectorstore.docstore.search(vectorstore.index_to_docstore_id[i]) for i in range(vectorstore.index.ntotal)]


class BM25Index:
    """BM25 (bm25s, Lucene variant) over a list of texts; `search` returns positions in that list."""

    def __init__(self, model: bm25s.BM25):
        self.model = model

    @classmethod
    def build(cls, texts: Iterable[str], k1: float = 1.5, b: float = 0.75, show_progress: bool = True) -> "BM25Index":
        corpus_tokens = [tokenize(t) for t in tqdm(texts, desc="Tokenizing", disable=not show_progress)]
        model = bm25s.BM25(k1=k1, b=b)
        model.index(corpus_tokens, show_progress=show_progress)
        return cls(model)

    def save(self, path: Path) -> None:
        self.model.save(str(path), show_progress=False)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        return cls(bm25s.BM25.load(str(path), show_progress=False))

    def search(self, query: str, k: int) -> list[int]:
        """Positions of the k best texts; texts sharing no term with the query are left out."""
        tokens = [t for t in tokenize(query) if t in self.model.vocab_dict]
        if not tokens:
            return []
        k = min(k, self.model.scores["num_docs"])
        ids, scores = self.model.retrieve([tokens], k=k, show_progress=False)
        return [int(i) for i, s in zip(ids[0], scores[0]) if s > 0]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Document]], weights: Sequence[float], k: int = 60
) -> list[Document]:
    """Merge ranked lists: score(d) = sum over lists of weight / (k + rank of d). Documents are matched by id.

    Only ranks are used, so BM25 scores and FAISS distances never need to be put on the same scale
    (Cormack et al., 2009; k = 60 is their default).
    """
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] = scores.get(doc.id, 0.0) + weight / (k + rank)
            docs.setdefault(doc.id, doc)
    return [docs[i] for i in sorted(scores, key=scores.__getitem__, reverse=True)]


class HybridRetriever(BaseRetriever):
    """LangChain retriever: top `fetch_k` from FAISS and from BM25, fused with RRF, first `k` returned.

    `weights` = (dense, BM25). (1, 0) is plain dense search, (0, 1) plain BM25.
    """

    vectorstore: FAISS
    bm25: BM25Index
    k: int = 5
    fetch_k: int = 50
    rrf_k: int = 60
    weights: tuple[float, float] = (1.0, 1.0)

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        dense_weight, bm25_weight = self.weights
        rankings, weights = [], []
        if dense_weight > 0:
            rankings.append(self.vectorstore.similarity_search(query, k=self.fetch_k))
            weights.append(dense_weight)
        if bm25_weight > 0:
            store, ids = self.vectorstore.docstore, self.vectorstore.index_to_docstore_id
            rankings.append([store.search(ids[i]) for i in self.bm25.search(query, self.fetch_k)])
            weights.append(bm25_weight)
        return reciprocal_rank_fusion(rankings, weights, self.rrf_k)[: self.k]
