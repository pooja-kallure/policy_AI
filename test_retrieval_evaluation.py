
import json
from pathlib import Path

from src.vectorstore.vector_store_service import vector_store_service
from src.retrieval.retrieval_service import retrieval_service
from src.evaluation.retrieval_evaluator import retrieval_evaluator


DATASET_PATH = Path("data/evaluation/retrieval_dataset.json")
TOP_K = 3


def main():
    # Load the evaluation questions.
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    # Load the persisted FAISS index.
    vector_store_service.load_index()

    all_metrics = []

    for item in dataset:
        question = item["question"]
        expected_pages = item["expected_pages"]

        # Retrieve the top K relevant chunks.
        results = retrieval_service.retrieve(
            query=question,
            top_k=TOP_K,
        )

        # Evaluate retrieved pages against expected pages.
        metrics = retrieval_evaluator.evaluate(
            retrieved_results=results,
            expected_pages=expected_pages,
            k=TOP_K,
        )

        all_metrics.append(metrics)

        retrieved_pages = [
            result["metadata"].get("page_number")
            for result in results
        ]

        print("\n" + "=" * 60)
        print("Question:", question)
        print("Expected pages:", expected_pages)
        print("Retrieved pages:", retrieved_pages)
        print("Precision@3:", round(metrics["precision_at_k"], 3))
        print("Recall@3:", round(metrics["recall_at_k"], 3))
        print("MRR:", round(metrics["mrr"], 3))

    # Calculate average metrics across all questions.
    if all_metrics:
        print("\n" + "=" * 60)
        print("OVERALL RETRIEVAL EVALUATION")

        for metric_name in all_metrics[0]:
            average = sum(
                metrics[metric_name] for metrics in all_metrics
            ) / len(all_metrics)

            print(f"{metric_name}: {average:.3f}")


if __name__ == "__main__":
    main()
