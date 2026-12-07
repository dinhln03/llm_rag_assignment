# RAG Assignment — Vietnamese Legal QA Chatbot

RAG trên corpus ~16k văn bản pháp luật, LLM là OpenAI `gpt-5.4-mini` (qua `langchain-openai`), quản lý môi trường bằng `uv`.

## Cài đặt

```bash
uv sync                    # tạo .venv (Python 3.12, torch CUDA 12.8)
cp .env.example .env       # rồi điền OPENAI_API_KEY
```

Mở notebook trong `notebooks/` và chọn kernel `.venv/bin/python`.

## Cấu trúc

```
Dataset/export_1/        16,440 văn bản .txt
RES.xlsx                 2,745 cặp câu hỏi - đáp án
demo.py                  demo dòng lệnh: hỏi một câu với bất kỳ hệ thống nào trong report
notebooks/
  EDA_topic.ipynb        khám phá dữ liệu, topic modelling
  Baseline.ipynb         baseline của đề, LLM = gpt-5.4-mini
  HybridSearch.ipynb     BM25 + dense (RRF), so sánh với baseline
  Agent.ipynb            agent LangGraph (tool tra kho BM25 + web search), so sánh với baseline
  LateChunking.ipynb     late chunking với bge-m3, so sánh với baseline
src/rag_assignment/
  config.py              Settings (pydantic-settings, đọc .env)
  llm.py                 get_llm() -> ChatOpenAI
  embeddings.py          get_embeddings() -> HuggingFaceEmbeddings
  data.py                load_qa(), load_documents(), split_documents(), so khớp số hiệu văn bản
  metrics.py             Cosine, Jaccard, Token Overlap, BLEU, ROUGE-L + evaluate()
  late_chunking.py       LateChunkingEmbedder (bge-m3, cửa sổ 8192 token)
  retrieval.py           FAISS inner product, Hit@k theo văn bản được trích dẫn
  hybrid.py              BM25Index (bm25s), HybridRetriever (RRF)
  compare.py             so sánh với baseline: Δ metric + Wilcoxon, Hit@k, tách nhóm câu hỏi
  agent.py               agent ReAct (StateGraph): search_legal_corpus + web_search
  testset.py             sinh bộ câu hỏi đa dạng từ corpus (chưa dùng trong notebook)
report/
  make_assets.py         sinh lại mọi bảng (tables/) và hình (figures/) của report
  main.tex               report (tiếng Anh), build bằng: cd report && latexmk -pdf main.tex
artifacts/               FAISS index và kết quả đánh giá (tự sinh, không commit)
```

## Dùng trong code

```python
from rag_assignment.config import get_settings
from rag_assignment.llm import get_llm

llm = get_llm()                      # model, temperature... lấy từ Settings
llm = get_llm(temperature=0.3)       # ghi đè từng tham số
print(llm.invoke("Xin chào").text)
```

## Demo và report

```bash
uv run python demo.py --example 34 --system all             # câu 34 của RES, mọi hệ thống, kèm đáp án tham chiếu
uv run python demo.py "Soft OTP là gì?" --system agent-web  # hệ thống: baseline hybrid bm25 agent agent-web agent-web-official
uv run python report/make_assets.py                         # bảng + hình cho report (cần các file kết quả trong artifacts/results)
cd report && latexmk -pdf main.tex
```
