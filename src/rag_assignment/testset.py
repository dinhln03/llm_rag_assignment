"""A diverse test set whose answers are all in the corpus, generated from the corpus itself.

RES has only 51 questions whose cited document is in the corpus, and they cite just 8 documents. Here documents are
sampled across document types, one content chunk is taken from each, and the LLM writes a question and a reference
answer from that chunk. Each question therefore has a known source document and a known source chunk.
"""

import random
import re
from collections import Counter, defaultdict

import pandas as pd
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from rag_assignment.data import ANSWER_COL, QUESTION_COL, REFERENCE_COL, source_key

# Type codes kept as their own group; everything else is "Khác".
MAIN_TYPES = ["QĐ", "TT", "NQ", "KH", "NĐ", "TB", "CT", "HD"]


def doc_type(filename: str) -> str:
    """Rough document type from the file name, e.g. '01_2008_CT-UBND.txt' -> 'CT'."""
    key = source_key(filename)
    if "TTLT" in key:
        return "TTLT"
    if "VBHN" in key:
        return "VBHN"
    if re.search(r"_QH\d*$", key):
        return "QH"  # laws and resolutions of the National Assembly
    code = re.match(r"[A-ZĐ]+", key.split("_")[-1])
    return code.group() if code and code.group() in MAIN_TYPES else "Khác"


def doc_year(filename: str, header: str = "") -> int | None:
    """Year from the file name, else from the 'ngày … tháng … năm …' line at the top of the document."""
    match = re.search(r"_((?:19|20)\d{2})_", source_key(filename)) or re.search(
        r"ngày\s*\d{1,2}\s*tháng\s*\d{1,2}\s*năm\s*((?:19|20)\d{2})", header, flags=re.IGNORECASE
    )
    return int(match.group(1)) if match else None


def _letter_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    return sum(c.isalpha() for c in chars) / len(chars) if chars else 0.0


def sample_chunks(
    chunks: list[Document], n: int = 100, seed: int = 0, min_chars: int = 1000
) -> list[tuple[Document, Document]]:
    """Pick n documents spread over document types and one content chunk of each.

    `chunks` must be in corpus order (as in the FAISS docstore). Returns (first chunk, chosen chunk) pairs; the first
    chunk holds the document's title. Rules:
    - only documents whose number is unique in the corpus, so a document number identifies one document;
    - the chosen chunk is neither the first (header) nor the last (signatures, recipients) when the document is long
      enough, has at least `min_chars` characters and is mostly letters (not a table of numbers);
    - each type gets a share proportional to the square root of its size, at least 2.
    """
    rng = random.Random(seed)
    by_source: dict[str, list[Document]] = defaultdict(list)
    for chunk in chunks:
        by_source[chunk.metadata["source"]].append(chunk)
    key_count = Counter(source_key(s) for s in by_source)

    candidates: dict[str, list[tuple[Document, Document]]] = defaultdict(list)
    for source in sorted(by_source):
        if key_count[source_key(source)] > 1:
            continue
        doc_chunks = by_source[source]
        inner = doc_chunks[1:-1] if len(doc_chunks) >= 3 else doc_chunks[:1]
        inner = [c for c in inner if len(c.page_content) >= min_chars and _letter_ratio(c.page_content) >= 0.6]
        if inner:
            candidates[doc_type(source)].append((doc_chunks[0], rng.choice(inner)))

    types = sorted(candidates)
    weight = {t: len(candidates[t]) ** 0.5 for t in types}
    quota = {t: min(len(candidates[t]), max(2, round(n * weight[t] / sum(weight.values())))) for t in types}
    while sum(quota.values()) > n:
        quota[max(quota, key=quota.get)] -= 1
    while sum(quota.values()) < n:
        open_types = [t for t in types if quota[t] < len(candidates[t])]
        quota[max(open_types, key=lambda t: weight[t] / quota[t])] += 1
    return [pair for t in types for pair in rng.sample(candidates[t], quota[t])]


class GeneratedQA(BaseModel):
    question: str = Field(description="Câu hỏi của người dùng, tiếng Việt")
    answer: str = Field(description="Câu trả lời tham chiếu, tiếng Việt")


PROMPT = """Bạn đang xây bộ câu hỏi kiểm thử cho một chatbot hỏi đáp pháp luật Việt Nam.

Phần đầu của văn bản (để biết đây là văn bản nào):
{header}

Đoạn trích từ văn bản đó:
{chunk}

Hãy viết MỘT câu hỏi mà người dân, doanh nghiệp hoặc cán bộ có thể hỏi, kèm câu trả lời, theo các yêu cầu:
- Câu hỏi trả lời được hoàn toàn bằng đoạn trích và hỏi vào nội dung chính của đoạn trích; không hỏi về số hiệu, ngày ký, người ký hay nơi nhận.
- Câu hỏi ngắn gọn như người dùng thật gõ vào chatbot: khoảng 15 đến 35 từ, chỉ hỏi một ý chính.
- Câu hỏi phải tự đứng được: nêu vừa đủ bối cảnh (cơ quan ban hành hoặc địa phương, lĩnh vực) để biết đang hỏi về quy định nào, nhưng KHÔNG ghi số hiệu văn bản.
- Diễn đạt lại bằng lời của người hỏi, dùng từ ngữ thông thường; không chép nguyên các cụm từ trong đoạn trích.
- Câu trả lời chính xác, đầy đủ, chỉ dựa vào đoạn trích, nêu căn cứ là văn bản nào, dài khoảng 3 đến 6 câu."""


def generate_testset(pairs: list[tuple[Document, Document]], llm: BaseChatModel, max_concurrency: int = 8) -> pd.DataFrame:
    """One question and reference answer per (first chunk, chosen chunk) pair, in RES's column layout."""
    prompts = [PROMPT.format(header=first.page_content[:500], chunk=chunk.page_content) for first, chunk in pairs]
    outputs = llm.with_structured_output(GeneratedQA).batch(prompts, config={"max_concurrency": max_concurrency})
    sources = [chunk.metadata["source"] for _, chunk in pairs]
    return pd.DataFrame(
        {
            QUESTION_COL: [o.question for o in outputs],
            ANSWER_COL: [o.answer for o in outputs],
            REFERENCE_COL: [source_key(s).replace("_", "/") for s in sources],
            "source": sources,
            "doc_type": [doc_type(s) for s in sources],
            "year": pd.array([doc_year(s, first.page_content[:500]) for s, (first, _) in zip(sources, pairs)], dtype="Int64"),
            "chunk_text": [chunk.page_content for _, chunk in pairs],
        }
    )
