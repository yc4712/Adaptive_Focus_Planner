from retrieval.embed_index import EmbeddingIndex

if __name__ == "__main__":
    index = EmbeddingIndex(
        chunks_path="data/processed/processed_chunks.json",
        embeddings_path="data/processed/chunk_embeddings.json",
        model="text-embedding-3-small",
    )

    index.build_index()

    query = "what kinds of work breaks improve recovery and restore energy?"
    results = index.search(query, top_k=5)

    print(f"Query: {query}")
    print()

    for result in results:
        print("=" * 80)
        print("rank:", result["rank"])
        print("score:", round(result["score"], 4))
        print("chunk_id:", result["chunk_id"])
        print("doc_id:", result["doc_id"])
        print("title:", result["title"])
        print("word_count:", result["word_count"])
        print("preview:", result["text"][:700])
        print()