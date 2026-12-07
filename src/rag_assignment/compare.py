"""Comparing an experiment's results with the baseline: same questions, paired tests."""

import pandas as pd
from scipy.stats import wilcoxon

from rag_assignment.metrics import METRIC_NAMES


def _wilcoxon_p(a: pd.Series, b: pd.Series) -> float:
    return wilcoxon(a, b).pvalue if (a != b).any() else float("nan")


def compare_metrics(baseline: pd.DataFrame, others: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean of each assignment metric for the baseline and every other run.

    For each run: the difference from the baseline and a Wilcoxon signed-rank p-value, paired by question.
    """
    base_mean = baseline[METRIC_NAMES].mean()
    columns = {("Baseline", "mean"): base_mean}
    for name, other in others.items():
        if len(baseline) != len(other) or not (baseline["question"].values == other["question"].values).all():
            raise ValueError(f"{name} must answer the same questions as the baseline, in the same order")
        mean = other[METRIC_NAMES].mean()
        columns[(name, "mean")] = mean
        columns[(name, "Δ")] = mean - base_mean
        columns[(name, "p")] = pd.Series([_wilcoxon_p(baseline[m], other[m]) for m in METRIC_NAMES], index=METRIC_NAMES)
    return pd.DataFrame(columns)


def hit_summary(hits: dict[str, pd.DataFrame], k: int) -> pd.DataFrame:
    """Hit@k and MRR@k of each retriever, over the answerable questions only (one row per retriever).

    Document level; chunk level too when the hits have it.
    """

    def mrr(ranks: pd.Series) -> float:
        return ranks.map(lambda r: 0.0 if pd.isna(r) else 1 / r).mean()

    rows = {}
    for name, h in hits.items():
        a = h[h["answerable"]]
        rows[name] = {"n (answerable)": len(a), f"Hit@{k}": a["hit"].mean(), f"MRR@{k}": mrr(a["first_hit_rank"])}
        if "chunk_hit" in a:  # questions written from one known chunk
            rows[name] |= {f"Chunk Hit@{k}": a["chunk_hit"].mean(), f"Chunk MRR@{k}": mrr(a["chunk_first_hit_rank"])}
    return pd.DataFrame(rows).T


def metrics_by_group(results: dict[str, pd.DataFrame], answerable: pd.Series) -> pd.DataFrame:
    """Mean metrics per system, split into questions whose source is in the corpus and the rest."""
    group = answerable.map({True: "answerable", False: "not in corpus"}).rename("group")
    table = pd.concat(
        {name: r[METRIC_NAMES].groupby(group).mean() for name, r in results.items()}, names=["system", "group"]
    ).swaplevel().sort_index()
    table.insert(0, "n", table.index.get_level_values("group").map(group.value_counts()))
    return table
