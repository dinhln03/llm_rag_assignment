"""Ask the legal QA systems of the report a question from the command line.

    uv run python demo.py "Soft OTP là gì và gồm những loại nào?"            # Agent (RAG + Web)
    uv run python demo.py "Soft OTP là gì?" --system bm25 baseline           # several systems
    uv run python demo.py --example 34 --system all                          # RES question 34, every system

Needs the baseline FAISS index (notebooks/Baseline.ipynb, section 1) and OPENAI_API_KEY in .env.
The BM25 index is built on first use (under a minute) if notebooks/HybridSearch.ipynb has not built it yet.
"""

import argparse
import textwrap

from langchain_community.vectorstores import FAISS

from rag_assignment.agent import (
    OFFICIAL_DOMAINS,
    build_agent,
    make_corpus_tool,
    make_web_search_tool,
    run_agent,
    system_prompt,
)
from rag_assignment.config import get_settings
from rag_assignment.data import ANSWER_COL, QUESTION_COL, REFERENCE_COL, load_qa
from rag_assignment.embeddings import get_embeddings
from rag_assignment.hybrid import BM25Index, HybridRetriever, faiss_documents
from rag_assignment.llm import get_llm

SYSTEMS = ["baseline", "hybrid", "bm25", "agent", "agent-web", "agent-web-official"]

# The baseline's prompt, used unchanged by the baseline, hybrid and BM25 systems.
RAG_PROMPT = """
Bạn là một trợ lý thông minh. Trả lời câu hỏi dựa trên ngữ cảnh sau.
Nếu không đủ thông tin, hãy nói rõ điều đó, không được tự bịa đặt.

Ngữ cảnh:
{context}

Câu hỏi: {question}
Trả lời ngắn gọn và chính xác nhất có thể:
"""


def load_retrievers() -> dict[str, HybridRetriever]:
    settings = get_settings()
    vectorstore = FAISS.load_local(
        str(settings.vectorstores_dir / "faiss_baseline"), get_embeddings(), allow_dangerous_deserialization=True
    )
    bm25_dir = settings.artifacts_dir / "bm25" / "faiss_baseline_chunks"
    if (bm25_dir / "params.index.json").exists():
        bm25 = BM25Index.load(bm25_dir)
    else:
        print("Building the BM25 index (once)...")
        bm25 = BM25Index.build([d.page_content for d in faiss_documents(vectorstore)])
        bm25_dir.mkdir(parents=True, exist_ok=True)
        bm25.save(bm25_dir)
    weights = {"baseline": (1.0, 0.0), "hybrid": (1.0, 1.0), "bm25": (0.0, 1.0)}  # (dense, BM25)
    return {name: HybridRetriever(vectorstore=vectorstore, bm25=bm25, k=5, weights=w) for name, w in weights.items()}


def answer(system: str, question: str, retrievers: dict[str, HybridRetriever], llm) -> tuple[str, str]:
    """The system's answer and a one-line note on what it did."""
    if system in ("baseline", "hybrid", "bm25"):
        docs = retrievers[system].invoke(question)
        context = "\n".join(d.page_content for d in docs)
        sources = ", ".join(dict.fromkeys(d.metadata["source"] for d in docs))
        return llm.invoke(RAG_PROMPT.format(context=context, question=question)).text, f"retrieved from: {sources}"
    tools = [make_corpus_tool(retrievers["bm25"])]
    if system == "agent-web":
        tools.append(make_web_search_tool())
    elif system == "agent-web-official":
        tools.append(make_web_search_tool(allowed_domains=OFFICIAL_DOMAINS))
    agent = build_agent(llm, tools, system_prompt(with_web=len(tools) > 1))
    response, trace = run_agent(agent, question)
    note = f"tool calls: {trace['tool_queries'] or '-'}"
    if trace["web_domains"]:
        note += f"\nweb sources: {trace['web_domains']}"
    return response, note + f"\ntime: {trace['latency_s']} s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="a question in Vietnamese")
    parser.add_argument("--example", type=int, help="use question number N of RES (0-based) instead")
    parser.add_argument("--system", nargs="+", default=["agent-web"], choices=[*SYSTEMS, "all"])
    args = parser.parse_args()
    if (args.question is None) == (args.example is None):
        parser.error("give either a question or --example N")

    question = args.question
    if args.example is not None:
        row = load_qa().iloc[args.example]
        question = row[QUESTION_COL]
        print(f"Reference document: {row[REFERENCE_COL]}")
        print("Reference answer:\n" + textwrap.indent(str(row[ANSWER_COL]).strip(), "  ") + "\n")
    systems = SYSTEMS if "all" in args.system else args.system

    retrievers, llm = load_retrievers(), get_llm()
    print(f"Question: {question}")
    for system in systems:
        response, note = answer(system, question, retrievers, llm)
        print(f"\n{'=' * 30} {system}\n{response}\n{'-' * 30}\n{note}")


if __name__ == "__main__":
    main()
