
import time


def evaluate_retrieval(vector_store, test_questions, k=3):

    results = []

    for test in test_questions:

        question = test["question"]
        expected_source = test["expected_source"]

        start_time = time.perf_counter()

        retrieved_docs = vector_store.similarity_search(
            question,
            k=k
        )

        end_time = time.perf_counter()

        latency = end_time - start_time

        retrieved_sources = [
            doc.metadata.get("source", "")
            for doc in retrieved_docs
        ]

        relevant_count = sum(
            1 for source in retrieved_sources
            if source == expected_source
        )

        precision = (
            relevant_count / len(retrieved_docs)
            if retrieved_docs else 0
        )

        recall = 1 if expected_source in retrieved_sources else 0

        results.append({
            "question": question,
            "expected_source": expected_source,
            "retrieved_sources": retrieved_sources,
            "precision_at_k": precision,
            "recall_at_k": recall,
            "latency_seconds": round(latency, 4)
        })

    return results
