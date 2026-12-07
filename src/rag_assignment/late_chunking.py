"""Late chunking (Günther et al., 2024, arXiv:2409.04701).

Naive chunking embeds every chunk on its own, so a chunk loses what the rest of its document says
(which law, which article, which subject). Late chunking runs the embedding model over the whole
document first and only then mean-pools the token embeddings that fall inside each chunk, so every
chunk vector is conditioned on its document.

Documents longer than the model's context are encoded in overlapping macro windows
("long late chunking"); each token keeps the embedding from the window where it has the most context.
"""

from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import torch
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


class LateChunkingEmbedder(Embeddings):
    """A long-context encoder (default BAAI/bge-m3) that embeds chunks late.

    - `embed_late(docs, chunks)`: late-chunked chunk vectors (mean pooling over each chunk's tokens).
    - `embed_query` / `embed_documents`: ordinary per-text vectors, so the object can serve as the
      LangChain `Embeddings` of a FAISS store (queries are embedded independently, as usual).
    All vectors are L2-normalized: use inner-product search.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        max_length: int = 8192,
        overlap: int = 512,
        batch_tokens: int = 16384,
        pooling: str = "cls",
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.overlap = overlap
        self.batch_tokens = batch_tokens
        self.pooling = pooling  # pooling for embed_query / embed_documents: "cls" (bge-m3 native) or "mean"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.model_max_length = 10**9  # whole documents are tokenized, windows are cut by hand
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModel.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa")
        self.model.to(self.device).eval()
        self.dim = self.model.config.hidden_size

    # ------------------------------------------------------------------ encoder

    @torch.inference_mode()
    def _encode(self, seqs: list[list[int]]) -> list[torch.Tensor]:
        """Hidden states of each token-id sequence (CLS/SEP added here and stripped from the output)."""
        tok = self.tokenizer
        width = max(len(s) for s in seqs) + 2
        input_ids = torch.full((len(seqs), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s) + 2] = torch.tensor([tok.cls_token_id, *s, tok.sep_token_id])
            mask[i, : len(s) + 2] = 1
        hidden = self.model(input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device)).last_hidden_state
        return [hidden[i, : len(s) + 2].float().cpu() for i, s in enumerate(seqs)]

    def _batches(self, items: list, length) -> Iterator[list]:
        """Group items (sorted by length) so that padded batch size stays under batch_tokens."""
        batch: list = []
        for item in sorted(items, key=length):
            if batch and (len(batch) + 1) * (length(item) + 2) > self.batch_tokens:
                yield batch
                batch = []
            batch.append(item)
        if batch:
            yield batch

    def _pool(self, hidden: torch.Tensor) -> np.ndarray:
        vec = hidden[0] if self.pooling == "cls" else hidden.mean(0)
        return torch.nn.functional.normalize(vec, dim=0).numpy()

    # ------------------------------------------------------- per-text vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Naive (independent) embedding of each text, truncated to max_length."""
        ids = self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_length - 2)["input_ids"]
        out: list = [None] * len(texts)
        for batch in self._batches(list(range(len(texts))), lambda i: len(ids[i])):
            for i, hidden in zip(batch, self._encode([ids[i] for i in batch])):
                out[i] = self._pool(hidden).tolist()
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    # ---------------------------------------------------------- late chunking

    def _windows(self, n_tokens: int) -> Iterator[tuple[int, int, int, int]]:
        """Macro windows over a document: (start, end, keep_lo, keep_hi) in token positions.

        Consecutive windows overlap by `overlap` tokens; the overlap is split in half so each token is
        kept from the window that gives it more surrounding context.
        """
        width = self.max_length - 2
        step = width - self.overlap
        half = self.overlap // 2
        start = 0
        while True:
            end = min(start + width, n_tokens)
            last = end == n_tokens
            yield start, end, (start + half if start else 0), (end if last else end - (self.overlap - half))
            if last:
                return
            start += step

    def embed_late(
        self, docs: list[Document], chunks: list[Document], group_tokens: int = 200_000, show_progress: bool = True
    ) -> np.ndarray:
        """Late-chunked embeddings for `chunks`, returned in the same order.

        Every chunk needs metadata["source"] (its parent's source) and metadata["start_index"]
        (character offset in the parent's text), as produced by `data.split_documents`.
        """
        chunks_of: dict[str, list[int]] = defaultdict(list)
        for j, chunk in enumerate(chunks):
            chunks_of[chunk.metadata["source"]].append(j)
        out = np.zeros((len(chunks), self.dim), dtype=np.float32)

        group: list[Document] = []
        group_chars = 0
        with tqdm(total=len(docs), desc="Late chunking", disable=not show_progress) as pbar:
            for doc in docs:
                if doc.metadata["source"] not in chunks_of:
                    pbar.update(1)
                    continue
                group.append(doc)
                group_chars += len(doc.page_content)
                if group_chars >= group_tokens * 4:  # ~3.8 characters per token in this corpus
                    self._late_group(group, chunks, chunks_of, out)
                    pbar.update(len(group))
                    group, group_chars = [], 0
            if group:
                self._late_group(group, chunks, chunks_of, out)
                pbar.update(len(group))
        return out

    def _late_group(self, docs: list[Document], chunks: list[Document], chunks_of: dict, out: np.ndarray) -> None:
        enc = self.tokenizer(
            [d.page_content for d in docs], add_special_tokens=False, return_offsets_mapping=True
        )
        token_ids = enc["input_ids"]

        # 1. Token embeddings of every document, encoded window by window.
        token_emb = [torch.empty((len(ids), self.dim)) for ids in token_ids]
        windows = [(d, *w) for d, ids in enumerate(token_ids) for w in self._windows(len(ids)) if ids]
        for batch in self._batches(windows, lambda w: w[2] - w[1]):
            hidden = self._encode([token_ids[d][s:e] for d, s, e, _, _ in batch])
            for (d, s, e, lo, hi), h in zip(batch, hidden):
                token_emb[d][lo:hi] = h[1 + lo - s : 1 + hi - s]  # +1 skips CLS

        # 2. Mean-pool the tokens that fall inside each chunk's character span.
        for d, doc in enumerate(docs):
            if not token_ids[d]:
                continue
            offsets = np.asarray(enc["offset_mapping"][d])
            for j in chunks_of[doc.metadata["source"]]:
                c0 = chunks[j].metadata["start_index"]
                c1 = c0 + len(chunks[j].page_content)
                t0 = int(np.searchsorted(offsets[:, 0], c0, side="left"))
                t1 = int(np.searchsorted(offsets[:, 1], c1, side="right"))
                if t1 <= t0:  # chunk shorter than one token
                    t0, t1 = min(t0, len(offsets) - 1), min(t0, len(offsets) - 1) + 1
                vec = token_emb[d][t0:t1].mean(0)
                out[j] = torch.nn.functional.normalize(vec, dim=0).numpy()
