# RAG Evaluation with LangSmith & Groq

A Retrieval-Augmented Generation (RAG) pipeline and automated evaluation suite built with LangChain, FAISS, Hugging Face embeddings, Groq LLMs, and LangSmith. It indexes three blog posts by Lilian Weng on LLM agents, prompt engineering, and adversarial attacks, answers questions via retrieval, and evaluates outputs using four LLM-as-a-judge metrics.

## Project Structure

- `config.py` — Central configuration for source URLs, chunking (`CHUNK_SIZE=220`, `CHUNK_OVERLAP=30`), embedding model (`all-MiniLM-L6-v2`), Groq models (`openai/gpt-oss-120b`), retriever `k` (`4`), and LangSmith evaluation settings.
- `indexer.py` — Scrapes the configured blog posts, splits them with `RecursiveCharacterTextSplitter`, generates embeddings, and saves a local FAISS index to `lilian_weng_faiss/`.
- `rag_app.py` — Loads the local FAISS index and defines `rag_bot(question, model=None)` (decorated with `@traceable`) to retrieve context chunks and generate concise answers via `ChatGroq`.
- `create_dataset.py` — Creates the `"Lilian Weng Blog RAG Eval"` dataset in LangSmith with 30 Q&A examples (if not already present).
- `evaluate_rag.py` — Runs LangSmith evaluation (`client.evaluate`) over the dataset using `ChatGroq` as a structured-output LLM judge.
- `rag.ipynb` — Exploratory notebook prototyping the RAG chain.
- `requirements.txt` — Python package dependencies.

## Prerequisites

- Python 3.11+
- API keys for Hugging Face, Groq, and LangSmith

## Setup

1. **Create and activate a virtual environment**

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**

   Create a `.env` file in the project root with the following variables:

   ```env
   HuggingFace_API_KEY=your_huggingface_api_key
   GROQ_API_KEY=your_groq_api_key
   LANGSMITH_API_KEY=your_langsmith_api_key
   LANGSMITH_TRACING=true
   ```

## Usage

### 1. Build the FAISS Vector Store

Fetch the blog posts, split them into chunks, and generate the local `lilian_weng_faiss/` index:

```bash
python indexer.py
```

### 2. Run the RAG App

Test a single question from the command line:

```bash
python rag_app.py
```

### 3. Create the LangSmith Evaluation Dataset

Upload the seed Q&A examples to LangSmith:

```bash
python create_dataset.py
```

### 4. Run Evaluation

Evaluate `rag_bot` against the LangSmith dataset:

```bash
python evaluate_rag.py
```

### Evaluation Metrics

`evaluate_rag.py` scores each example with boolean grades (`score` + reasoning `comment`) across four dimensions:

| Evaluator | What It Measures |
| --- | --- |
| `correctness` | Factual accuracy of the predicted answer compared to the ground-truth answer. |
| `relevance` | Whether the predicted answer directly and helpfully addresses the question. |
| `groundedness` | Whether every claim in the answer is strictly supported by the retrieved documents. |
| `retrieval_relevance` | Whether the retrieved documents contain relevant facts needed to answer the question. |

Results and traces can be viewed in your LangSmith dashboard under the configured `EXPERIMENT_PREFIX` (`rag-gpt-oss-120b`).

### Automated Evaluation in CI

`.github/workflows/eval.yml` runs automatically on pull requests modifying `config.py` or `rag_app.py`. It builds the FAISS index, ensures the LangSmith dataset exists, executes `python evaluate_rag.py`, and fails the check if `correctness` or `groundedness` falls below `85%` (`0.85`).

Configure the following repository secrets in GitHub for the workflow:
- `GROQ_API_KEY` (required)
- `LANGSMITH_API_KEY` (required)
- `HUGGINGFACE_API_KEY` (optional)
