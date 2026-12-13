import os
from dotenv import load_dotenv

load_dotenv()

URLS = [
    "https://lilianweng.github.io/posts/2023-06-23-agent/",
    "https://lilianweng.github.io/posts/2023-03-15-prompt-engineering/",
    "https://lilianweng.github.io/posts/2023-10-25-adv-attack-llm/",
]

os.environ["USER_AGENT"] = "my-rag-app"
hf_token = os.getenv("HuggingFace_API_KEY") or os.getenv("HF_TOKEN")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token

CHUNK_SIZE = 220
CHUNK_OVERLAP = 30

EMBEDDING_MODEL= "all-MiniLM-L6-v2"

INDEX_PATH = "lilian_weng_faiss"

RETRIEVER_K = 4

RAG_MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-120b"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
TEMPERATURE = 0

# LangSmith Evaluation Settings
DATASET_NAME = "Lilian Weng Blog RAG Eval"
EXPERIMENT_PREFIX = f"rag-{RAG_MODEL.split('/')[-1]}"
MAX_CONCURRENCY = 2
CORRECTNESS_THRESHOLD = 0.85
GROUNDEDNESS_THRESHOLD = 0.85
