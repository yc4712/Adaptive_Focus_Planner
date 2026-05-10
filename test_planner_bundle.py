from planner.planner_orchestrator import build_planner_bundle

if __name__ == "__main__":
    bundle = build_planner_bundle(
        user_id="demo_user",
        task_type="writing",
        time_of_day="afternoon",
        energy=2,
        last_outcome="fatigued",
    )

    print("=" * 100)
    print("PERSONALIZED LLM RESULT")
    print("=" * 100)
    print("status:", bundle["personalized_llm"]["status"])
    print("rationale:", bundle["personalized_llm"]["rationale"])
    print("plan:")
    for block in bundle["personalized_llm"]["plan"]:
        print("  ", block)

    print()
    print("=" * 100)
    print("RAG EVIDENCE DEBUG")
    print("=" * 100)
    print("rag_query:")
    print(bundle["evidence"]["rag_query"])
    print()

    rag_evidence = bundle["evidence"]["rag_evidence"]
    print(f"rag_evidence_count: {len(rag_evidence)}")
    print()

    for item in rag_evidence[:5]:
        print("-" * 100)
        print("rank:", item.get("rank"))
        print("score:", round(float(item.get("score", 0.0)), 4))
        print("chunk_id:", item.get("chunk_id"))
        print("doc_id:", item.get("doc_id"))
        print("title:", item.get("title"))
        print("preview:", item.get("text", "")[:700])
        print()

    print("=" * 100)
    print("MEMORY DEBUG")
    print("=" * 100)
    print("memory_focus:", bundle["evidence"]["memory_focus"])
    print("memory_summary:", bundle["evidence"]["memory_summary"])