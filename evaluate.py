from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    Faithfulness,
    LLMContextRecall,
    FactualCorrectness
)

from ragas.llms import LangchainLLMWrapper
from config import llm

evaluator_llm = LangchainLLMWrapper(llm)

samples = [
    {
        "user_input": "What is the logical design of IoT?",

        "retrieved_contexts": [
    "Logical design of IoT is the abstract design "
    "of how components such as computers, sensors "
    "and actuators are arranged to perform a function.",

    "IoT logical design includes functional blocks, "
    "communication models and communication APIs."
        ],

        "response": (
            "Logical design of IoT describes the abstract "
            "arrangement of system components. It includes "
            "functional blocks, communication models "
            "and communication APIs."
        ),

        "reference": (
            "Logical design of IoT is the abstract design "
            "of how components such as computers, sensors "
            "and actuators are arranged to perform a function. "
            "It includes functional blocks, communication "
            "models and communication APIs."
        )
    }
]

dataset = EvaluationDataset.from_list(samples)

results = evaluate(
    dataset=dataset,
    metrics=[
        Faithfulness(),
        LLMContextRecall(),
        FactualCorrectness()
    ],
    llm=evaluator_llm
)

print(results)