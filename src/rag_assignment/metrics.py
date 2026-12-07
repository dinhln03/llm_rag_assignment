"""Evaluation metrics from the assignment (same formulas as the baseline notebook).

Kept in one place so the baseline and every improved pipeline are scored identically.
"""

import re
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from langchain_core.embeddings import Embeddings
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

from rag_assignment.data import ANSWER_COL, QUESTION_COL

METRIC_NAMES = ["Cosine_Similarity", "Jaccard_Similarity", "Token_Overlap", "BLEU_Score", "ROUGE_L"]


def normalize_text(text: str) -> str:
    text = str(text).lower().replace("\n", " ").strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def cosine_similarity_score(pred: str, true: str, emb_model: Embeddings) -> float:
    if not pred or not true:
        return 0.0
    pred_vec = emb_model.embed_query(pred)
    true_vec = emb_model.embed_query(true)
    return float(cosine_similarity([pred_vec], [true_vec])[0][0])


def jaccard_similarity(pred: str, true: str) -> float:
    pred_words = set(normalize_text(pred).split())
    true_words = set(normalize_text(true).split())
    return len(pred_words & true_words) / len(pred_words | true_words) if pred_words and true_words else 0.0


def token_overlap_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not true_words:
        return 0.0
    return sum((Counter(pred_words) & Counter(true_words)).values()) / len(true_words)


def bleu_score_simple(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    overlap = sum((Counter(pred_words) & Counter(true_words)).values())
    precision = overlap / len(pred_words)
    bp = 1.0 if len(pred_words) >= len(true_words) else np.exp(1 - len(true_words) / len(pred_words))
    return bp * precision


def rouge_l_score(pred: str, true: str) -> float:
    pred_words = normalize_text(pred).split()
    true_words = normalize_text(true).split()
    if not pred_words or not true_words:
        return 0.0
    m, n = len(pred_words), len(true_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_words[i - 1] == true_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    precision = lcs / m
    recall = lcs / n
    return 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0


def compute_metrics(pred: str, true: str, emb_model: Embeddings) -> dict[str, float]:
    return {
        "Cosine_Similarity": cosine_similarity_score(pred, true, emb_model),
        "Jaccard_Similarity": jaccard_similarity(pred, true),
        "Token_Overlap": token_overlap_score(pred, true),
        "BLEU_Score": bleu_score_simple(pred, true),
        "ROUGE_L": rouge_l_score(pred, true),
    }


def evaluate(
    df: pd.DataFrame,
    answer_fn: Callable[[str], str | tuple[str, dict]],
    emb_model: Embeddings,
    retry_waits: tuple[float, ...] = (30, 60, 120),
    max_workers: int = 1,
) -> pd.DataFrame:
    """Answer every question in `df` with `answer_fn` and score it against the reference answer.

    Returns one row per question, in `df`'s order: question, reference, response, error and the five metrics.
    `answer_fn` may also return (answer, extra): the extra fields (e.g. an agent's tool calls) become columns.
    `max_workers` > 1 answers that many questions at once (threads).
    A failed call (e.g. rate limit or server overload) is retried after each wait in `retry_waits` seconds;
    if it still fails it is logged, kept in the `error` column and scored as an empty answer, as in the baseline.
    """

    def answer(item: tuple) -> tuple[str, dict, str | None]:
        idx, question = item
        error = None
        for wait in (*retry_waits, None):
            try:
                out = answer_fn(question)
                response, extra = out if isinstance(out, tuple) else (out, {})
                return response, extra, None
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                if wait is None:
                    print(f"Error at question {idx} (giving up): {error[:200]}")
                else:
                    print(f"Error at question {idx}, retrying in {wait:.0f}s: {error[:200]}")
                    time.sleep(wait)
        return "", {}, error

    items = list(df[QUESTION_COL].items())
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        answers = list(tqdm(pool.map(answer, items), total=len(items), desc="Evaluating RAG"))

    rows = []
    for (_, row), (response, extra, error) in zip(df.iterrows(), answers):
        ground_truth = str(row[ANSWER_COL]).strip()
        rows.append(
            {
                "question": row[QUESTION_COL],
                "ground_truth": ground_truth,
                "response": response,
                "error": error,
                **extra,
                **compute_metrics(response, ground_truth, emb_model),
            }
        )
    results = pd.DataFrame(rows)
    if n_failed := results["error"].notna().sum():
        print(f"WARNING: {n_failed} question(s) failed and were scored as empty answers.")
    return results
