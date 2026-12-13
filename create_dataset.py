from langsmith import Client
import config

client = Client()

examples = [
    # LLM Powered Autonomous Agents
    {
        "inputs": {"question": "What are the three components of an LLM autonomous agent?"},
        "outputs": {"answer": "Planning, memory, and tool use."},
    },
    {
        "inputs": {"question": "How does ReAct combine reasoning and acting?"},
        "outputs": {"answer": "ReAct prompts the LLM to generate alternating Thought, Action, and Observation steps so it can reason in natural language and interact with external tools."},
    },
    {
        "inputs": {"question": "How does Tree of Thoughts extend Chain of Thought?"},
        "outputs": {"answer": "Tree of Thoughts decomposes a problem into thought steps and generates multiple reasoning possibilities at each step to form a tree structure, which is explored using breadth-first search (BFS) or depth-first search (DFS) with each state evaluated by a classifier prompt or majority vote."},
    },
    {
        "inputs": {"question": "How does LLM+P perform long-horizon planning?"},
        "outputs": {"answer": "LLM+P uses the Planning Domain Definition Language (PDDL) as an intermediate interface: the LLM translates the task into Problem PDDL, calls an external classical planner using a Domain PDDL to generate a plan, and translates the resulting PDDL plan back into natural language."},
    },
    {
        "inputs": {"question": "In the Reflexion framework, how is hallucination defined in the heuristic function?"},
        "outputs": {"answer": "Hallucination is defined as encountering a sequence of consecutive identical actions that lead to the same observation in the environment."},
    },
    {
        "inputs": {"question": "How does Chain of Hindsight (CoH) train a model to improve its outputs?"},
        "outputs": {"answer": "CoH presents the model with a sequence of past outputs annotated with human ratings and hindsight feedback ranked by reward, and fine-tunes the model to predict the best final output conditioned on that feedback sequence."},
    },
    {
        "inputs": {"question": "What are the two subtypes of human long-term memory, and how does long-term memory map to LLM agents?"},
        "outputs": {"answer": "The two subtypes of human long-term memory are explicit (declarative) memory and implicit (procedural) memory; in LLM agents, long-term memory maps to an external vector store accessible via fast retrieval."},
    },
    {
        "inputs": {"question": "How does HNSW speed up approximate nearest neighbor search?"},
        "outputs": {"answer": "HNSW builds hierarchical layers of small-world graphs where upper layers provide long-range shortcuts and lower layers contain the data points, starting search at the top layer and descending layer by layer to refine the search."},
    },
    {
        "inputs": {"question": "What are the four stages of the HuggingGPT framework?"},
        "outputs": {"answer": "The four stages of HuggingGPT are task planning, model selection, task execution, and response generation."},
    },
    {
        "inputs": {"question": "What are the three main challenges of building LLM-centered autonomous agents noted in Lilian Weng's post?"},
        "outputs": {"answer": "Finite context length, challenges in long-term planning and task decomposition, and the reliability of natural language interfaces."},
    },

    # Prompt Engineering
    {
        "inputs": {"question": "What is the difference between zero-shot and few-shot prompting?"},
        "outputs": {"answer": "Zero-shot prompting asks the model to perform a task directly without examples, whereas few-shot prompting provides high-quality input-output demonstrations in the prompt."},
    },
    {
        "inputs": {"question": "What three biases contribute to high variance in few-shot classification according to Zhao et al. (2021)?"},
        "outputs": {"answer": "Majority label bias, recency bias, and common token bias."},
    },
    {
        "inputs": {"question": "What is a general recommendation for ordering in-context examples in few-shot prompts?"},
        "outputs": {"answer": "Keep the selected examples diverse, relevant to the test sample, and in random order to avoid majority label bias and recency bias."},
    },
    {
        "inputs": {"question": "What is self-consistency sampling in prompting?"},
        "outputs": {"answer": "Self-consistency sampling generates multiple outputs with temperature greater than 0 and selects the best final answer among the candidates, typically via majority vote (or unit tests for programming tasks)."},
    },
    {
        "inputs": {"question": "What are the two main types of Chain-of-Thought (CoT) prompting?"},
        "outputs": {"answer": "Few-shot CoT, which provides demonstrations with step-by-step reasoning chains, and zero-shot CoT, which appends natural language prompts like 'Let's think step by step' to elicit reasoning before the answer."},
    },
    {
        "inputs": {"question": "How does the STaR (Self-Taught Reasoner) method work when training data lacks rationales?"},
        "outputs": {"answer": "STaR asks the LLM to generate reasoning chains, keeps only the rationales that lead to correct ground-truth answers, and iteratively fine-tunes the model on those generated rationales until convergence."},
    },
    {
        "inputs": {"question": "What is Self-Ask prompting?"},
        "outputs": {"answer": "Self-Ask repeatedly prompts the model to ask and answer follow-up questions—optionally using search engine results—to build the reasoning process iteratively."},
    },
    {
        "inputs": {"question": "How does Automatic Prompt Engineer (APE) find an effective instruction?"},
        "outputs": {"answer": "APE prompts an LLM to generate candidate instructions from input-output demonstrations, filters and scores them on a training set, and optionally refines the top candidates via iterative Monte Carlo search."},
    },
    {
        "inputs": {"question": "How do PAL and Program of Thoughts (PoT) decouple computation from reasoning?"},
        "outputs": {"answer": "They prompt the LLM to generate programming language statements to solve a reasoning problem and offload execution to an external runtime such as a Python interpreter."},
    },
    {
        "inputs": {"question": "How does Toolformer filter candidate API call annotations during training?"},
        "outputs": {"answer": "Toolformer executes each candidate API call and keeps only those where including the API call and its result reduces the weighted cross-entropy loss on future tokens by more than a threshold compared to omitting the result."},
    },

    # Adversarial Attacks on LLMs
    {
        "inputs": {"question": "What is a white-box vs black-box adversarial attack on LLMs?"},
        "outputs": {"answer": "White-box attacks assume full access to model weights and gradients, while black-box attacks only interact with the model via inputs and outputs without internal access."},
    },
    {
        "inputs": {"question": "What are the five types of adversarial attacks on LLMs presented in Lilian Weng's post?"},
        "outputs": {"answer": "Token manipulation, gradient-based attacks, jailbreak prompting, human red-teaming, and model red-teaming."},
    },
    {
        "inputs": {"question": "How do TextFooler and BERT-Attack construct adversarial text examples?"},
        "outputs": {"answer": "They first identify the most important, vulnerable words that alter model predictions the most when removed, and then replace those words with semantically similar substitutes (synonyms via embedding similarity and POS filtering in TextFooler, or masked LM predictions in BERT-Attack)."},
    },
    {
        "inputs": {"question": "Why does GBDA use the Gumbel-Softmax approximation, and what limitation does it have?"},
        "outputs": {"answer": "GBDA uses Gumbel-Softmax to make discrete categorical token sampling differentiable for gradient-based optimization, and it is restricted to token replacement rather than token deletion or addition."},
    },
    {
        "inputs": {"question": "What are Universal Adversarial Triggers (UAT)?"},
        "outputs": {"answer": "UATs are short, input-agnostic token sequences found via gradient-guided search that can be prepended or appended to any input from a dataset to trigger a target prediction or behavior."},
    },
    {
        "inputs": {"question": "How does Greedy Coordinate Gradient (GCG) in Zou et al. (2023) search for adversarial suffixes?"},
        "outputs": {"answer": "GCG computes top-k single-token substitution candidates per suffix position with the largest negative gradient of the NLL loss, randomly samples a batch of candidates, evaluates their exact loss, and greedily picks the best substitution across iterations."},
    },
    {
        "inputs": {"question": "What are the two failure modes of LLM safety training identified by Wei et al. (2023) for jailbreak attacks?"},
        "outputs": {"answer": "Competing objectives (where instruction-following conflicts with safety goals) and mismatched generalization (where inputs are out-of-distribution for safety training but within pretraining capabilities, such as Base64 or ciphers)."},
    },
    {
        "inputs": {"question": "What are the three steps of the Explore-Establish-Exploit red-teaming pipeline in Casper et al. (2023)?"},
        "outputs": {"answer": "Explore by sampling and clustering diverse model outputs, Establish by collecting human labels to train a harmfulness classifier, and Exploit by using RL with a diversity constraint to train an adversarial prompt generator."},
    },
    {
        "inputs": {"question": "How does FLIRT update its in-context exemplars during red-teaming?"},
        "outputs": {"answer": "FLIRT uses a feedback loop to update in-context examples with successful unsafe prompts using strategies such as FIFO, LIFO, Scoring (a priority queue optimizing effectiveness, diversity, and low toxicity), and Scoring-LIFO."},
    },
    {
        "inputs": {"question": "What text preprocessing defenses did Jain et al. (2023) test against adversarial prompts?"},
        "outputs": {"answer": "They tested paraphrasing inputs with an LLM and retokenization (breaking tokens into smaller pieces using BPE-dropout) to disrupt adversarial token combinations while preserving semantic meaning."},
    },
]


if not client.has_dataset(dataset_name = config.DATASET_NAME):
    dataset = client.create_dataset(config.DATASET_NAME)
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created dataset '{config.DATASET_NAME}' with {len(examples)} examples.")
else:
    print(f"Dataset '{config.DATASET_NAME}' already exists.")