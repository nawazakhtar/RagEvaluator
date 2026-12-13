from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langsmith import Client
from pydantic import BaseModel, Field

import config
from rag_app import rag_bot

judge_llm = ChatGroq(
    model=config.JUDGE_MODEL,
    api_key=config.GROQ_API_KEY,
    temperature=config.TEMPERATURE,
)

class Grade(BaseModel):
    explanation: str = Field(description="Brief reasoning for the grade")
    score: bool = Field(description="True if criteria met, False otherwise")

structured_judge = judge_llm.with_structured_output(Grade)

def run_judge(instructions: str, content: str) -> dict:
    prompt = ChatPromptTemplate.from_messages([
        ("system", instructions),
        ("human", "{content}"),
    ])
    result: Grade = (prompt | structured_judge).invoke({"content": content})
    return {"score": result.score, "comment": result.explanation}

def correctness(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    instructions = "Grade whether the predicted answer is factually accurate compared to the ground-truth answer."
    content = (
        f"Question: {inputs['question']}\n"
        f"Ground-Truth Answer: {reference_outputs['answer']}\n"
        f"Predicted Answer: {outputs['answer']}"
    )
    return run_judge(instructions, content)

def relevance(inputs: dict, outputs: dict) -> dict:
    instructions = "Grade whether the predicted answer directly and helpfully addresses the user's question."
    content = f"Question: {inputs['question']}\nPredicted Answer: {outputs['answer']}"
    return run_judge(instructions, content)

def groundedness(outputs: dict) -> dict:
    docs_text = "\n\n".join(d.page_content for d in outputs["documents"])
    instructions = "Grade whether every claim in the predicted answer is strictly supported by the retrieved documents without hallucinating outside facts."
    content = f"Retrieved Documents:\n{docs_text}\n\nPredicted Answer: {outputs['answer']}"
    return run_judge(instructions, content)

def retrieval_relevance(inputs: dict, outputs: dict) -> dict:
    docs_text = "\n\n".join(d.page_content for d in outputs["documents"])
    instructions = "Grade whether the retrieved documents contain relevant facts needed to answer the user's question."
    content = f"Question: {inputs['question']}\nRetrieved Documents:\n{docs_text}"
    return run_judge(instructions, content)

def target(inputs: dict) -> dict:
    return rag_bot(inputs["question"])

if __name__ == "__main__":
    client = Client()
    client.evaluate(
        target,
        data=config.DATASET_NAME,
        evaluators=[correctness, relevance, groundedness, retrieval_relevance],
        experiment_prefix=config.EXPERIMENT_PREFIX,
        max_concurrency=config.MAX_CONCURRENCY,
        metadata={
            "rag_model": config.RAG_MODEL,
            "judge_model": config.JUDGE_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "retriever_k": config.RETRIEVER_K,
        },
    )
