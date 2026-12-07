"""Loading the RES question-answer dataset and the legal-document corpus."""

import re
import unicodedata

import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_assignment.config import get_settings

QUESTION_COL = "Câu Hỏi"
ANSWER_COL = "Trả lời"
REFERENCE_COL = "Số hiệu VBPL (Trích xuất)"


def load_qa(n: int | None = None) -> pd.DataFrame:
    """Read the first sheet of RES.xlsx (question, answer, cited document number, ...).

    `n` keeps only the first n pairs; the assignment requires evaluating at least 100.
    """
    df = pd.read_excel(get_settings().qa_path, sheet_name=0)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return df.head(n).reset_index(drop=True) if n else df


def load_documents(n_docs: int | None = None) -> list[Document]:
    """Load the corpus with the baseline's normalization: newlines -> spaces, lower case.

    Files are read in sorted order; metadata["source"] is the file name.
    """
    doc_dir = get_settings().documents_dir
    files = sorted(f for f in doc_dir.iterdir() if f.suffix == ".txt")[:n_docs]
    return [
        Document(
            page_content=f.read_text(encoding="utf-8").replace("\n", " ").lower().strip(),
            metadata={"source": f.name},
        )
        for f in files
    ]


def split_documents(docs: list[Document], chunk_size: int = 2000, chunk_overlap: int = 50) -> list[Document]:
    """Split like the baseline (2000 / 50 characters) and record each chunk's character offset.

    metadata["start_index"] is where the chunk starts in its parent document's text.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len, add_start_index=True
    )
    return splitter.split_documents(docs)


# --- Matching retrieved chunks to the document a question cites ---


def doc_key(number: str) -> str:
    """Canonical form of a document number, e.g. '50/2024/TT-NHNN' -> '50_2024_TT-NHNN'."""
    return unicodedata.normalize("NFC", str(number)).upper().replace("/", "_").replace(" ", "").strip()


def source_key(filename: str) -> str:
    """Document number behind a corpus file name; drops '.txt' and the '_1', '_2' duplicate suffix."""
    return doc_key(re.sub(r"_\d+$", "", filename.removesuffix(".txt")))


def cited_keys(reference: str) -> set[str]:
    """Document numbers listed in the RES 'Số hiệu VBPL' cell (may hold several)."""
    return {doc_key(r) for r in re.split(r"[,;\n]", str(reference)) if r.strip()}
