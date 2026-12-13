from langsmith import Client
import config

client = Client()

examples = [
    {
        "inputs": {"question": "What are the three components of an LLM autonomous agent?"},
        "outputs": {"answer": "Planning, memory, and tool use."},
    },
    {
        "inputs": {"question": "What is the difference between zero-shot and few-shot prompting?"},
        "outputs": {"answer": "Zero-shot prompting asks the model to perform a task directly without examples, whereas few-shot prompting provides high-quality input-output demonstrations in the prompt."},
    },
    {
        "inputs": {"question": "What is a white-box vs black-box adversarial attack on LLMs?"},
        "outputs": {"answer": "White-box attacks assume full access to model weights and gradients, while black-box attacks only interact with the model via inputs and outputs without internal access."},
    },
    {
        "inputs": {"question": "How does ReAct combine reasoning and acting?"},
        "outputs": {"answer": "ReAct prompts the LLM to generate alternating Thought, Action, and Observation steps so it can reason in natural language and interact with external tools."},
    },
]


if not client.has_dataset(dataset_name = config.DATASET_NAME):
    dataset = client.create_dataset(config.DATASET_NAME)
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created dataset '{config.DATASET_NAME}' with {len(examples)} examples.")
else:
    print(f"Dataset '{config.DATASET_NAME}' already exists.")