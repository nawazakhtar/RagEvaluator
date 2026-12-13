from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

import config


embeddings = HuggingFaceEmbeddings(model_name = config.EMBEDDING_MODEL)

vector_store = FAISS.load_local(config.INDEX_PATH, embeddings, allow_dangerous_deserialization=True)

retriever = vector_store.as_retriever(search_kwargs={"k": config.RETRIEVER_K})

llm = ChatGroq(
    model = config.RAG_MODEL,
    api_key = config.GROQ_API_KEY,
    temperature = config.TEMPERATURE,
)

prompt = ChatPromptTemplate.from_template(
    "Context:{context}\n\nQuestion: {question}\nAnswer concisely:"
)

answer_chain =  prompt | llm | StrOutputParser()

def get_context_text(docs):
     return "\n\n".join(d.page_content for d in docs)

@traceable
def rag_bot(question: str, model: str | None = None) -> dict:
    active_chain = answer_chain

    if model:
        custom_llm = ChatGroq(model = model, api_key=config.GROQ_API_KEY, temperature=config.TEMPERATURE)
        active_chain = prompt | custom_llm | StrOutputParser()

    docs = retriever.invoke(question)
    context_text = get_context_text(docs=docs)
    answer = active_chain.invoke({"context": context_text, "question": question})
    return {"answer": answer, "documents": docs}

if __name__ == "__main__":
    print(rag_bot("What are the three components of an LLM autonomous agent?")["answer"])


