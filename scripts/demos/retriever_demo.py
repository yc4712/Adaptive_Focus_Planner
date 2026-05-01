from retrieval.retriever import RAGRetriever

if __name__ == "__main__":
    retriever = RAGRetriever(
        chunks_path="data/processed/processed_chunks.json",
        embeddings_path="data/processed/chunk_embeddings.json",
        model="text-embedding-3-small",
    )

    context = {
        "task_type": "writing",
        "time_of_day": "afternoon",
        "energy_level": "low",
        "last_outcome": "fatigued",
        "stress_level": "moderate",
        "notes": "Need guidance on breaks and recovery to maintain focus.",
    }

    debug = retriever.retrieve_with_debug(context, top_k=5, fetch_k=12)

    print("QUERY:")
    print(debug["query"])
    print()

    print("FINAL EVIDENCE:")
    print()

    for item in debug["final_evidence"]:
        print("=" * 80)
        print("rank:", item["rank"])
        print("score:", round(item["score"], 4))
        print("chunk_id:", item["chunk_id"])
        print("doc_id:", item["doc_id"])
        print("title:", item["title"])
        print("word_count:", item["word_count"])
        print("preview:", item["text"][:700])
        print()