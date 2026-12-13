import os
import sys
from collections import defaultdict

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

def summarize_and_check_thresholds(results, thresholds: dict[str, float]) -> bool:
    """Print per-metric evaluation pass rates and verify required thresholds."""
    scores_by_metric: dict[str, list[float]] = defaultdict(list)

    for row in results:
        eval_container = (
            row.get("evaluation_results")
            if isinstance(row, dict)
            else getattr(row, "evaluation_results", None)
        )
        if eval_container is None:
            continue

        eval_items = (
            eval_container.get("results", [])
            if isinstance(eval_container, dict)
            else getattr(eval_container, "results", [])
        )
        for item in eval_items:
            key = item.get("key") if isinstance(item, dict) else getattr(item, "key", None)
            score = item.get("score") if isinstance(item, dict) else getattr(item, "score", None)
            if key is not None and score is not None:
                scores_by_metric[key].append(float(score))

    print("\n=== Evaluation Summary ===")
    for metric, scores in sorted(scores_by_metric.items()):
        avg = sum(scores) / len(scores)
        print(f"{metric}: {avg:.2%} ({sum(scores):.0f}/{len(scores)})")

    passed = True
    for metric, threshold in thresholds.items():
        scores = scores_by_metric.get(metric, [])
        if not scores:
            print(f"FAIL: No scores recorded for '{metric}' (required >= {threshold:.2%}).")
            passed = False
            continue
        avg = sum(scores) / len(scores)
        if avg < threshold:
            print(f"FAIL: '{metric}' is {avg:.2%}, below threshold {threshold:.2%}.")
            passed = False
        else:
            print(f"PASS: '{metric}' is {avg:.2%} (>= {threshold:.2%}).")

    return passed

if __name__ == "__main__":
    client = Client()
    results = client.evaluate(
        target,
        data=config.DATASET_NAME,
        evaluators=[correctness, relevance, groundedness, retrieval_relevance],
        experiment_prefix=config.EXPERIMENT_PREFIX,
        max_concurrency=config.MAX_CONCURRENCY,
        blocking=True,
        metadata={
            "rag_model": config.RAG_MODEL,
            "judge_model": config.JUDGE_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "retriever_k": config.RETRIEVER_K,
        },
    )

    thresholds = {
        "correctness": float(os.getenv("CORRECTNESS_THRESHOLD", config.CORRECTNESS_THRESHOLD)),
        "groundedness": float(os.getenv("GROUNDEDNESS_THRESHOLD", config.GROUNDEDNESS_THRESHOLD)),
    }
    if not summarize_and_check_thresholds(results, thresholds):
        sys.exit(1)
