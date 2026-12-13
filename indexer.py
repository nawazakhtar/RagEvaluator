import bs4
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

import config


def build_index():
    bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))

    ## Load the documents from WebBasedLoader
    loader = WebBaseLoader(web_paths = config.URLS, bs_kwargs= {
        "parse_only": bs4_strainer
     })

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size = config.CHUNK_SIZE, chunk_overlap = config.CHUNK_OVERLAP)

    docs_split = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name = config.EMBEDDING_MODEL)

    vector_store = FAISS.from_documents(embedding = embeddings, documents = docs_split)

    vector_store.save_local(config.INDEX_PATH)


if __name__ == "__main__": 
    build_index()