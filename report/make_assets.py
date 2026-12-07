"""Build the tables and figures of the report from the data and the saved evaluation results.

Run from the project root:  uv run python report/make_assets.py
Writes report/tables/*.tex and report/figures/*.pdf and prints the numbers quoted in the text.
"""

import re
import unicodedata
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from rag_assignment.config import get_settings
from rag_assignment.data import (
    ANSWER_COL,
    QUESTION_COL,
    REFERENCE_COL,
    cited_keys,
    load_documents,
    load_qa,
    source_key,
    split_documents,
)
from rag_assignment.metrics import METRIC_NAMES, normalize_text
from rag_assignment.retrieval import answerable_mask, corpus_keys
from rag_assignment.testset import doc_type, doc_year

ROOT = Path(__file__).resolve().parent
TABLES, FIGURES = ROOT / "tables", ROOT / "figures"
TABLES.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
settings = get_settings()
MODEL = settings.llm_model

# --- figure style: validated categorical slots 1-3, gray for the baseline, recessive chrome ---
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.6, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
})
WIDTH = 6.4  # inches, the text width of the report


def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def write_table(name, body):
    (TABLES / f"{name}.tex").write_text(body.strip() + "\n", encoding="utf-8")


def fmt_int(n):
    return f"{n:,}".replace(",", "\\,")


# ======================================================================== corpus
print("== corpus")
files = sorted(settings.documents_dir.glob("*.txt"))
rows = []
for f in files:
    text = f.read_text(encoding="utf-8")
    rows.append({"file": f.name, "chars": len(text), "words": len(text.split()),
                 "type": doc_type(f.name), "year": doc_year(f.name, text[:500]), "key": source_key(f.name)})
corpus = pd.DataFrame(rows)
chunks = split_documents(load_documents())
chunks_per_doc = pd.Series(Counter(c.metadata["source"] for c in chunks))
key_counts = corpus["key"].value_counts()
year_known = corpus["year"].dropna()

stats = {
    "files": len(corpus),
    "total_chars_M": corpus["chars"].sum() / 1e6,
    "total_words_M": corpus["words"].sum() / 1e6,
    "chars_median": corpus["chars"].median(), "chars_mean": corpus["chars"].mean(),
    "chars_p90": corpus["chars"].quantile(0.9), "chars_max": corpus["chars"].max(),
    "chunks": len(chunks), "chunks_median": chunks_per_doc.median(), "chunks_max": chunks_per_doc.max(),
    "single_chunk_docs": (chunks_per_doc == 1).sum(),
    "distinct_numbers": len(key_counts), "shared_numbers": (key_counts > 1).sum(),
    "files_with_shared_number": key_counts[key_counts > 1].sum(),
    "year_known": len(year_known), "year_min": int(year_known.min()), "year_max": int(year_known.max()),
    "share_since_2010": (year_known >= 2010).mean(),
}
for k, v in stats.items():
    print(f"  {k}: {v}")

write_table("corpus", rf"""
\begin{{tabular}}{{@{{}}lr@{{}}}}
\toprule
Property & Value\\
\midrule
Documents (text files) & {fmt_int(stats['files'])}\\
Distinct document numbers & {fmt_int(stats['distinct_numbers'])}\\
\quad numbers shared by several files & {fmt_int(stats['shared_numbers'])} ({fmt_int(stats['files_with_shared_number'])} files)\\
Total size & {stats['total_chars_M']:.0f}\,M characters, {stats['total_words_M']:.0f}\,M syllables\\
Characters per document: median / mean & {fmt_int(round(stats['chars_median']))} / {fmt_int(round(stats['chars_mean']))}\\
Characters per document: 90th pct.\ / max & {fmt_int(round(stats['chars_p90']))} / {fmt_int(stats['chars_max'])}\\
Chunks (2\,000 / 50 characters) & {fmt_int(stats['chunks'])}\\
Chunks per document: median / max & {stats['chunks_median']:.0f} / {fmt_int(stats['chunks_max'])}\\
Issue year known & {fmt_int(stats['year_known'])} documents, {stats['year_min']}--{stats['year_max']}\\
\quad issued in 2010 or later & {100 * stats['share_since_2010']:.1f}\,\%\\
\bottomrule
\end{{tabular}}""")

TYPE_NAMES = {"QĐ": "Decision (QĐ)", "TT": "Circular (TT)", "NQ": "Resolution (NQ)", "KH": "Plan (KH)",
              "NĐ": "Decree (NĐ)", "TTLT": "Joint circular (TTLT)", "TB": "Notice (TB)", "CT": "Directive (CT)",
              "HD": "Guidance (HD)", "VBHN": "Consolidated text (VBHN)", "QH": "National Assembly (QH)",
              "Khác": "Other"}
types = corpus["type"].value_counts()
decades = (year_known // 10 * 10).astype(int).value_counts().sort_index()

fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.1), gridspec_kw={"width_ratios": [1.25, 1, 1]})
ax = axes[0]
order = types.sort_values()
ax.barh([TYPE_NAMES[t] for t in order.index], order.values, color=BLUE, height=0.7, edgecolor="white", linewidth=0.8)
ax.set_xlabel("documents")
ax.set_title("(a) Document type", loc="left")
grid(ax)
ax = axes[1]
ax.bar([f"{d}s" for d in decades.index], decades.values, color=BLUE, width=0.75, edgecolor="white", linewidth=0.8)
ax.set_ylabel("documents")
ax.set_title("(b) Issue decade", loc="left")
ax.tick_params(axis="x", rotation=60)
grid(ax, "y")
ax = axes[2]
bins = np.logspace(np.log10(max(100, corpus["chars"].min())), np.log10(corpus["chars"].max()), 40)
ax.hist(corpus["chars"].clip(lower=bins[0]), bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
ax.axvline(2000, color=ORANGE, linewidth=1.4, zorder=3)
ymax = ax.get_ylim()[1]
ax.annotate("chunk size\n(2,000 chars)", xy=(2000, ymax * 0.93), xytext=(6e4, ymax * 0.93), va="top", fontsize=6.8,
            color=INK2, arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 0.6})
ax.set_xscale("log")
ax.set_xlabel("characters per document (log scale)")
ax.set_ylabel("documents")
ax.set_title("(c) Document length", loc="left")
grid(ax, "y")
fig.tight_layout(w_pad=1.2)
save(fig, "corpus")

# ======================================================================== RES dataset
print("== RES")
qa = load_qa()
refs = qa[REFERENCE_COL].astype(str).str.strip()
not_extracted = refs.eq("Không trích xuất được")
cited = Counter(k for r in refs[~not_extracted] for k in cited_keys(r))
answerable_all = answerable_mask(qa)
first100 = qa.head(100)
answerable_100 = answerable_mask(first100)
q_words = qa[QUESTION_COL].astype(str).str.split().str.len()
a_chars = qa[ANSWER_COL].astype(str).str.len()
a_words = qa[ANSWER_COL].astype(str).str.split().str.len()
cited_in_corpus = {k: n for k, n in cited.items() if k in corpus_keys()}
first100_cited = Counter(k for r in first100.loc[answerable_100, REFERENCE_COL] for k in cited_keys(r) & corpus_keys())
judged = qa["Trả lời có đúng không? "].notna()
res = {
    "pairs": len(qa), "not_extracted": not_extracted.sum(), "distinct_cited": len(cited),
    "cited_in_corpus": len(cited_in_corpus), "answerable_all": answerable_all.sum(),
    "answerable_100": answerable_100.sum(), "first100_cited": dict(first100_cited),
    "q_words_median": q_words.median(), "q_words_mean": q_words.mean(),
    "a_chars_median": a_chars.median(), "a_chars_mean": a_chars.mean(), "a_words_median": a_words.median(),
    "a_chars_mean_100": first100[ANSWER_COL].astype(str).str.len().mean(),
    "judged_rows": judged.sum(),
    "judged_ref_correct": (qa.loc[judged, "Reference có đúng không?"] == 1).sum(),
    "judged_answer_correct": (qa.loc[judged, "Trả lời có đúng không? "] == 1).sum(),
    "cited_in_corpus_counts": dict(sorted(cited_in_corpus.items(), key=lambda x: -x[1])),
}
for k, v in res.items():
    print(f"  {k}: {v}")

# Topic agreement between questions and document titles (same regexes as notebooks/EDA_topic.ipynb)
LOAI = "QUYẾT ĐỊNH|THÔNG TƯ LIÊN TỊCH|THÔNG TƯ|NGHỊ ĐỊNH|NGHỊ QUYẾT|KẾ HOẠCH|CHỈ THỊ|THÔNG BÁO|HƯỚNG DẪN|CÔNG VĂN|BÁO CÁO|LUẬT|BỘ LUẬT|PHÁP LỆNH"
title_re = re.compile(r"\n\s*(" + LOAI + r")[^\n]*\n(.{20,500}?)\n\s*\n", re.S)
titles = []
for f in files:
    match = title_re.search(unicodedata.normalize("NFC", f.read_text(encoding="utf-8", errors="replace"))[:5000])
    if match:
        titles.append(re.sub(r"\s+", " ", match.group(2)).strip().lower())
titles = pd.Series(titles)
questions = qa[QUESTION_COL].astype(str).map(lambda s: unicodedata.normalize("NFC", s).lower())
KEYWORDS = {
    "Banking,\ncredit": r"ngân hàng|tín dụng|ngoại hối|ngoại tệ|lãi suất|tài khoản|tiền gửi|cho vay|thanh toán|tiền mặt|thẻ",
    "Labour, civil service,\nsocial insurance": r"lao động|bảo hiểm xã hội|việc làm|tiền lương|công chức|viên chức|nghỉ hưu|thất nghiệp",
}
topic = pd.DataFrame({name: {"questions": 100 * questions.str.contains(p).mean(), "titles": 100 * titles.str.contains(p).mean()}
                      for name, p in KEYWORDS.items()}).T
print(f"  titles extracted: {len(titles)}\n{topic.round(1)}")

top = pd.Series(cited).sort_values(ascending=False).head(10)
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.2), gridspec_kw={"width_ratios": [1.05, 0.95, 1.2]})
ax = axes[0]
x = np.arange(len(topic))
for i, (col, color, label) in enumerate([("questions", BLUE, "RES questions"), ("titles", ORANGE, "corpus titles")]):
    bars = ax.bar(x + (i - 0.5) * 0.36, topic[col], width=0.34, color=color, label=label, edgecolor="white", linewidth=0.8)
    for b, v in zip(bars, topic[col]):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=6.5, color=INK2)
ax.set_xticks(x, ["Banking,\ncredit", "Labour, social\ninsurance"], fontsize=6.8)
ax.set_ylabel("% containing a keyword")
ax.set_ylim(0, 112)
ax.set_yticks([0, 20, 40, 60, 80])
ax.legend(loc="upper center", ncol=2, handlelength=1, columnspacing=0.8, fontsize=6.8)
ax.set_title("(a) Topic of questions vs. corpus", loc="left")
grid(ax, "y")
ax = axes[1]
parts = [("in\ncorpus", res["answerable_all"], BLUE),
         ("not in\ncorpus", res["pairs"] - res["not_extracted"] - res["answerable_all"], GRAY),
         ("no\nnumber", res["not_extracted"], "#cfcfcf")]
ax.bar(range(3), [p[1] for p in parts], color=[p[2] for p in parts], width=0.7, edgecolor="white", linewidth=0.8)
for i, p in enumerate(parts):
    ax.text(i, p[1] + 40, f"{p[1]:,}", ha="center", fontsize=7, color=INK2)
ax.set_xticks(range(3), [p[0] for p in parts], fontsize=6.8)
ax.set_xlabel("cited document")
ax.set_ylabel("QA pairs")
ax.set_title("(b) Can the corpus answer it?", loc="left")
grid(ax, "y")
ax = axes[2]
labels = [k.replace("_", "/") for k in top.index][::-1]
assert not any(k in corpus_keys() for k in top.index)  # the note below says so
ax.barh(labels, top.values[::-1], color=GRAY, height=0.7, edgecolor="white", linewidth=0.8)
ax.text(0.97, 0.04, "none of the ten\nis in the corpus", transform=ax.transAxes, ha="right", va="bottom",
        fontsize=6.8, color=INK2)
ax.set_xlabel("QA pairs citing it")
ax.set_title("(c) Most cited documents", loc="left")
grid(ax)
fig.tight_layout(w_pad=1.0)
save(fig, "res")

write_table("res", rf"""
\begin{{tabular}}{{@{{}}lr@{{}}}}
\toprule
Property & Value\\
\midrule
Question--answer pairs & {fmt_int(res['pairs'])}\\
Question length (syllables): median / mean & {res['q_words_median']:.0f} / {res['q_words_mean']:.1f}\\
Reference answer length (characters): median / mean & {fmt_int(round(res['a_chars_median']))} / {fmt_int(round(res['a_chars_mean']))}\\
Pairs without an extracted document number & {fmt_int(res['not_extracted'])}\\
Distinct cited document numbers & {res['distinct_cited']}\\
\quad of which present in the corpus & {res['cited_in_corpus']}\\
Pairs whose cited document is in the corpus (``answerable'') & {res['answerable_all']} ({100 * res['answerable_all'] / res['pairs']:.1f}\,\%)\\
\quad among the first 100 pairs (evaluation set) & {res['answerable_100']}\\
Pairs with a manual judgement of a reference system (URAx-Law) & {res['judged_rows']}\\
\bottomrule
\end{{tabular}}""")

# ======================================================================== results
print("== results")
SYSTEMS = {
    "Baseline (dense)": "baseline",
    "Hybrid RAG (BM25 + dense)": "hybrid_bm25_sbert",
    "BM25 RAG": "bm25",
    "Agent (RAG)": "agent_rag",
    "Agent (RAG + Web)": "agent_rag_web",
    "Agent (RAG + official Web)": "agent_rag_web_official",
}
SHORT = {"Baseline (dense)": "Baseline", "Hybrid RAG (BM25 + dense)": "Hybrid RAG", "BM25 RAG": "BM25 RAG",
         "Agent (RAG)": "Agent (RAG)", "Agent (RAG + Web)": "Agent (RAG+Web)",
         "Agent (RAG + official Web)": "Agent (RAG+off.\\ Web)"}
METRIC_LABEL = {"Cosine_Similarity": "Cosine", "Jaccard_Similarity": "Jaccard", "Token_Overlap": "Token Overlap",
                "BLEU_Score": "BLEU", "ROUGE_L": "ROUGE-L"}
results = {name: pd.read_csv(settings.results_dir / f"{prefix}_{MODEL}.csv") for name, prefix in SYSTEMS.items()}
eval_qa = load_qa(100)
for name, r in results.items():
    assert (r["question"].values == eval_qa[QUESTION_COL].values).all(), name
    assert r["error"].isna().all(), name
base = results["Baseline (dense)"]
answerable = answerable_mask(eval_qa).values


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def stars(p):
    return "^{***}" if p < 0.001 else "^{**}" if p < 0.01 else "^{*}" if p < 0.05 else ""


means = pd.DataFrame({n: r[METRIC_NAMES].mean() for n, r in results.items()}).T
pvals = pd.DataFrame({n: {m: (wilcoxon(base[m], r[m]).pvalue if n != "Baseline (dense)" else np.nan) for m in METRIC_NAMES}
                      for n, r in results.items()}).T
print(means.round(4))
print(pvals.round(4))
best = means.idxmax()
lines = []
for n in SYSTEMS:
    cells = []
    for m in METRIC_NAMES:
        v = f"{means.loc[n, m]:.4f}"
        v = rf"\mathbf{{{v}}}" if best[m] == n else v
        cells.append(f"${v}{'' if n == 'Baseline (dense)' else stars(pvals.loc[n, m])}$")
    lines.append(f"{n} & " + " & ".join(cells) + r"\\")
    if n in ("Baseline (dense)", "BM25 RAG"):
        lines.append(r"\midrule")
delta = 100 * (means.loc["Agent (RAG + Web)"] - means.loc["Baseline (dense)"]) / means.loc["Baseline (dense)"]
write_table("main_results", r"""
\begin{tabular}{@{}lccccc@{}}
\toprule
System & Cosine & Jaccard & Token Overlap & BLEU & ROUGE-L\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")
write_table("main_gain", "Relative gain of Agent (RAG + Web) over the baseline: "
            + ", ".join(f"{METRIC_LABEL[m]} {delta[m]:+.0f}\\,\\%" for m in METRIC_NAMES) + ".")

# by group
lines = []
for group, mask in [("answerable ($n=21$)", answerable), ("not in corpus ($n=79$)", ~answerable)]:
    lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{group}}}}}\\")
    g_means = pd.DataFrame({n: r.loc[mask, METRIC_NAMES].mean() for n, r in results.items()}).T
    g_best = g_means.idxmax()
    for n in SYSTEMS:
        cells = [(rf"$\mathbf{{{g_means.loc[n, m]:.4f}}}$" if g_best[m] == n else f"{g_means.loc[n, m]:.4f}") for m in METRIC_NAMES]
        lines.append(rf"\quad {n} & " + " & ".join(cells) + r"\\")
    print(group, "\n", g_means.round(4))
write_table("groups", r"""
\begin{tabular}{@{}lccccc@{}}
\toprule
System & Cosine & Jaccard & Token Overlap & BLEU & ROUGE-L\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")

# answer characteristics and agent behaviour
NO_INFO = (r"không (?:có )?đủ (?:thông tin|căn cứ|dữ liệu)|không có thông tin|không tìm thấy|chưa tìm thấy"
           r"|không được cung cấp|không đề cập|không có quy định|không có đoạn nào")
lines = []
for n, r in results.items():
    resp = r["response"].fillna("")
    words = resp.map(lambda s: len(normalize_text(s).split()))
    abstain = 100 * resp.str.contains(NO_INFO, case=False).mean()
    if "n_web_calls" in r:
        web = 100 * (r["n_web_calls"] > 0).mean()
        calls = (r["n_corpus_calls"] + r["n_web_calls"]).mean()
        lat = r["latency_s"].mean()
        tvpl = 100 * r["web_domains"].astype("string").fillna("").str.contains("thuvienphapluat").mean()
        agent_cells = f"{calls:.2f} & {web:.0f}\\,\\% & " + (f"{tvpl:.0f}\\,\\%" if web > 0 else "--") + f" & {lat:.1f}"
    else:
        agent_cells = "-- & -- & -- & --"
    lines.append(f"{n} & {fmt_int(round(resp.str.len().mean()))} & {words.mean():.0f} & {abstain:.0f}\\,\\% & {agent_cells}\\\\")
    print(f"  {n}: chars {resp.str.len().mean():.0f}, words {words.mean():.0f}, abstain {abstain:.0f}%")
write_table("behaviour", r"""
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Answer} & \multicolumn{4}{c}{Agent behaviour}\\
\cmidrule(lr){2-4}\cmidrule(l){5-8}
System & chars & words & ``no info'' & tool calls & web used & cites TVPL & latency (s)\\
\midrule
""" + "\n".join(lines) + r"""
\midrule
Reference answers (RES) & """ + fmt_int(round(res["a_chars_mean_100"])) + " & "
              + f"{eval_qa[ANSWER_COL].astype(str).map(lambda s: len(normalize_text(s).split())).mean():.0f}" + r""" & & & & & \\
\bottomrule
\end{tabular}""")

# leakage control: how much of the web gain survives without thuvienphapluat.vn
rag, web, off = (means.loc[n] for n in ("Agent (RAG)", "Agent (RAG + Web)", "Agent (RAG + official Web)"))
lines = []
for m in METRIC_NAMES:
    gain_all, gain_off = web[m] - rag[m], off[m] - rag[m]
    p_off_web = wilcoxon(results["Agent (RAG + official Web)"][m], results["Agent (RAG + Web)"][m]).pvalue
    p_off_rag = wilcoxon(results["Agent (RAG + official Web)"][m], results["Agent (RAG)"][m]).pvalue
    lines.append(f"{METRIC_LABEL[m]} & {rag[m]:.4f} & {web[m]:.4f} ({gain_all:+.4f}) & {off[m]:.4f} ({gain_off:+.4f}) & "
                 f"{100 * gain_off / gain_all:.0f}\\,\\% & {fmt_p(p_off_rag)} & {fmt_p(p_off_web)}\\\\")
write_table("leakage", r"""
\begin{tabular}{@{}lcccccc@{}}
\toprule
Metric & Agent (RAG) & + Web (all sites) & + official Web & gain kept & $p$ vs.\ RAG & $p$ vs.\ all sites\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")
print((TABLES / "leakage.tex").read_text())

# retrieval (notebooks/HybridSearch.ipynb, section 2: deterministic, no LLM involved)
RETRIEVAL = {  # name: (Hit@5, MRR@5) on the 21 answerable evaluation questions, and on all 51 answerable RES questions
    "Dense (baseline, vietnamese-sbert)": (0.190, 0.123, 0.176, 0.111),
    "BM25": (0.857, 0.644, 0.706, 0.494),
    "Hybrid (RRF of dense and BM25)": (0.333, 0.190, 0.392, 0.212),
}
lines = [f"{n} & {a:.3f} & {b:.3f} & {c:.3f} & {d:.3f}\\\\" for n, (a, b, c, d) in RETRIEVAL.items()]
write_table("retrieval", r"""
\begin{tabular}{@{}lcccc@{}}
\toprule
& \multicolumn{2}{c}{Evaluation set ($n=21$)} & \multicolumn{2}{c}{All RES ($n=51$)}\\
\cmidrule(lr){2-3}\cmidrule(l){4-5}
Retriever & Hit@5 & MRR@5 & Hit@5 & MRR@5\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}""")

# ======================================================================== result figures
names = list(SYSTEMS)
colors = [GRAY, BLUE, BLUE, ORANGE, ORANGE, ORANGE]
fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.0), sharey=True)
y = np.arange(len(names))[::-1]
for ax, m in zip(axes, METRIC_NAMES):
    ax.barh(y, means[m].values, color=colors, height=0.72, edgecolor="white", linewidth=0.8)
    for yi, v in zip(y, means[m].values):
        ax.text(v + means[m].max() * 0.03, yi, f"{v:.2f}", va="center", fontsize=6.3, color=INK2)
    ax.set_xlim(0, means[m].max() * 1.32)
    ax.set_title(METRIC_LABEL[m])
    ax.tick_params(axis="x", labelsize=6.5)
    grid(ax)
axes[0].set_yticks(y, [SHORT[n].replace("\\ ", " ") for n in names])
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (GRAY, BLUE, ORANGE)],
           labels=["baseline", "retrieval changes only (same prompt)", "agents (LangGraph)"],
           loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.1))
fig.tight_layout(w_pad=0.6)
save(fig, "results")

fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.3), sharey=True)
y = np.arange(len(names))[::-1]
for ax, m in zip(axes, ["ROUGE_L", "Jaccard_Similarity"]):
    for i, (mask, color, label) in enumerate([(answerable, BLUE, "answerable (n = 21)"), (~answerable, ORANGE, "not in corpus (n = 79)")]):
        vals = [results[n].loc[mask, m].mean() for n in names]
        ax.barh(y + (0.5 - i) * 0.38, vals, height=0.36, color=color, label=label, edgecolor="white", linewidth=0.8)
        for yi, v in zip(y + (0.5 - i) * 0.38, vals):
            ax.text(v + 0.005, yi, f"{v:.2f}", va="center", fontsize=6, color=INK2)
    ax.set_xlim(0, 0.44)
    ax.set_title(METRIC_LABEL[m], loc="left")
    grid(ax)
axes[0].set_yticks(y, [SHORT[n].replace("\\ ", " ") for n in names])
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.06))
fig.tight_layout(w_pad=1.0, rect=(0, 0.06, 1, 1))
save(fig, "groups")

# length sensitivity: pooled over the 600 answers of the six systems
pool = pd.concat([r.assign(system=n) for n, r in results.items()], ignore_index=True)
pool["words"] = pool["response"].fillna("").map(lambda s: len(normalize_text(s).split()))
rho = {m: spearmanr(pool["words"], pool[m]).statistic for m in METRIC_NAMES}
print("Spearman rho (answer length vs metric):", {METRIC_LABEL[m]: round(v, 2) for m, v in rho.items()})
edges = [0, 50, 100, 150, 200, 300, 10_000]
labels = ["<50", "50–99", "100–149", "150–199", "200–299", "≥300"]
pool["bin"] = pd.cut(pool["words"], edges, right=False, labels=labels)
binned = pool.groupby("bin", observed=False)[METRIC_NAMES].mean()
counts = pool["bin"].value_counts().reindex(labels)
fig, ax = plt.subplots(figsize=(WIDTH * 0.62, 2.2))
for m, color, marker in [("Token_Overlap", BLUE, "o"), ("BLEU_Score", ORANGE, "s"), ("ROUGE_L", AQUA, "^")]:
    ax.plot(range(len(labels)), binned[m], color=color, linewidth=1.6, marker=marker, markersize=4.5,
            label=f"{METRIC_LABEL[m]} (ρ = {rho[m]:.2f})")
ax.set_xticks(range(len(labels)), [f"{l}\n(n={c})" for l, c in zip(labels, counts)], fontsize=6.8)
ax.set_xlabel("answer length (syllables)")
ax.set_ylabel("mean score")
ax.legend(loc="upper left")
grid(ax, "y")
fig.tight_layout()
save(fig, "length")
print("bins:", counts.to_dict())
print("done")
