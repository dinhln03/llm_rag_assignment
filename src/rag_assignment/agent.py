"""LangGraph agent with two tools: search the indexed legal corpus (RAG) and search the web.

The graph is the ReAct loop, built explicitly:

    START -> agent --(tool calls)--> tools -> agent -> ... --(no tool call)--> END
"""

import re
import time
from urllib.parse import urlparse

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from rag_assignment.data import source_key
from rag_assignment.llm import get_llm

CORPUS_TOOL = "search_legal_corpus"
WEB_TOOL = "web_search"

# Official government sources (subdomains included): the national legal-document databases (vbpl.vn and
# vbpl.moj.gov.vn of the Ministry of Justice), the Government portal and Official Gazette, and the State Bank.
OFFICIAL_DOMAINS = ["vbpl.vn", "moj.gov.vn", "chinhphu.vn", "congbao.chinhphu.vn", "sbv.gov.vn"]


def make_corpus_tool(retriever: BaseRetriever) -> BaseTool:
    """RAG tool: the retriever's top chunks, each labelled with its document number."""

    @tool(CORPUS_TOOL)
    def search_legal_corpus(query: str) -> str:
        """Search the indexed collection of about 16,000 Vietnamese legal documents (laws, decrees, circulars,
        decisions, ...). Returns the 5 most relevant passages with their document numbers.
        Write the query in Vietnamese with the key legal terms of the question."""
        docs = retriever.invoke(query)
        if not docs:
            return "Không tìm thấy đoạn văn bản nào."
        return "\n\n".join(
            f"[{i}] Văn bản số {source_key(d.metadata['source']).replace('_', '/')}:\n{d.page_content}"
            for i, d in enumerate(docs, start=1)
        )

    return search_legal_corpus


def _citation_urls(message: BaseMessage) -> list[str]:
    """URLs cited by a Responses-API answer, without OpenAI's utm tag, in order and without duplicates."""
    urls = [
        annotation["url"]
        for block in message.content
        if isinstance(block, dict)
        for annotation in block.get("annotations") or []
        if annotation.get("url")
    ]
    return list(dict.fromkeys(re.sub(r"[?&]utm_source=openai", "", u) for u in urls))


def make_web_search_tool(search_llm: BaseChatModel | None = None, allowed_domains: list[str] | None = None) -> BaseTool:
    """Web tool: OpenAI's built-in `web_search` (Responses API), run by its own model call.

    The searching model reads the pages and returns a summary with citations; the tool passes on the summary and
    the cited URLs. `allowed_domains` restricts the search to those sites and their subdomains.
    """
    spec = {"type": "web_search", "user_location": {"type": "approximate", "country": "VN"}}
    if allowed_domains:
        spec["filters"] = {"allowed_domains": allowed_domains}
    model = (search_llm or get_llm(use_responses_api=True)).bind_tools([spec])

    @tool(WEB_TOOL)
    def web_search(query: str) -> str:
        """Search the web for Vietnamese legal information that the local collection does not have, e.g. recent
        documents (2024-2025) or documents missing from the collection. Returns a summary of what was found,
        with document numbers, articles and source URLs."""
        response = model.invoke(
            "Tìm trên web các quy định pháp luật Việt Nam liên quan và tóm tắt đầy đủ, chính xác, "
            f"nêu rõ số hiệu văn bản và điều khoản: {query}"
        )
        sources = "\n".join(f"- {url}" for url in _citation_urls(response)) or "- (không có)"
        return f"{response.text}\n\nNguồn:\n{sources}"

    return web_search


def system_prompt(with_web: bool) -> str:
    tools = "- search_legal_corpus: tra cứu kho văn bản pháp luật đã lập chỉ mục (khoảng 16.000 văn bản)."
    steps = "1. Luôn tra cứu kho văn bản trước."
    if with_web:
        tools += "\n- web_search: tìm kiếm trên Internet."
        steps += (
            "\n2. Nếu các đoạn tìm được không chứa thông tin để trả lời (ví dụ câu hỏi về văn bản mới hoặc văn bản "
            "không có trong kho), hãy dùng web_search."
        )
    return f"""Bạn là trợ lý hỏi đáp pháp luật Việt Nam. Bạn có các công cụ:
{tools}

Cách làm:
{steps}
Có thể tra cứu lại với từ khóa khác, nhưng tổng cộng không quá 3 lần gọi công cụ.

Khi trả lời:
- Chỉ dựa trên thông tin tìm được, không bịa đặt. Nếu vẫn không đủ thông tin, nói rõ điều đó.
- Trả lời trực tiếp và đầy đủ ý, nêu căn cứ pháp lý (số hiệu văn bản, điều, khoản).
- Viết bằng tiếng Việt."""


def build_agent(llm: BaseChatModel, tools: list[BaseTool], prompt: str) -> CompiledStateGraph:
    """The ReAct graph: the model either calls tools (then sees their output) or answers."""
    model = llm.bind_tools(tools)

    def call_model(state: MessagesState) -> dict:
        return {"messages": [model.invoke([SystemMessage(prompt), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # "tools" when the model called a tool, else END
    graph.add_edge("tools", "agent")
    return graph.compile()


def run_agent(agent: CompiledStateGraph, question: str, recursion_limit: int = 16) -> tuple[str, dict]:
    """Answer one question; also return what the agent did (tool calls, web sources, time)."""
    start = time.time()
    messages = agent.invoke({"messages": [("user", question)]}, config={"recursion_limit": recursion_limit})["messages"]
    calls = [call for m in messages if isinstance(m, AIMessage) for call in m.tool_calls]
    web_outputs = [m.content for m in messages if isinstance(m, ToolMessage) and m.name == WEB_TOOL]
    urls = [url for out in web_outputs for url in re.findall(r"^- (https?://\S+)", out, flags=re.MULTILINE)]
    trace = {
        "n_corpus_calls": sum(c["name"] == CORPUS_TOOL for c in calls),
        "n_web_calls": sum(c["name"] == WEB_TOOL for c in calls),
        "web_domains": "; ".join(sorted({urlparse(u).netloc.removeprefix("www.") for u in urls})),
        "tool_queries": " | ".join(f"{c['name']}: {c['args'].get('query', '')}" for c in calls),
        "latency_s": round(time.time() - start, 1),
    }
    return messages[-1].text, trace
