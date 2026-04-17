# Adaptive Focus Planner

An LLM-powered adaptive focus planning system that generates **short-horizon work/break schedules** personalized to a user's task mix, energy level, time of day, recent outcomes, and historical patterns.

Instead of using a fixed Pomodoro timer, this project explores whether a planner grounded in **LLM reasoning**, **retrieved productivity heuristics**, and **user memory** can produce more realistic and useful schedules.

---

## Project Goal

Traditional focus timers use a fixed structure such as **25 minutes of work followed by 5 minutes of break**, regardless of task type, personal work rhythm, energy level, or recent interruptions. This project builds an adaptive planner that recommends the **next 3 focus blocks** based on context and personalization.

This repository is designed as both:
- a **working prototype**
- a **research-style project** comparing fixed baselines, hard-coded adaptive planning, and LLM-based planning with memory and retrieval

---

## Core Idea

The planner uses three kinds of signals:

1. **Immediate context**
   - current tasks
   - time of day
   - energy level
   - last session outcome

2. **User memory**
   - learned patterns from previous sessions
   - examples:
     - coding in the morning usually works best at 45 minutes
     - reading in the afternoon is better in shorter blocks

3. **Retrieved guidance**
   - general productivity heuristics retrieved from a curated knowledge base
   - examples:
     - deep work is often better earlier in the day
     - low-energy periods may benefit from shorter blocks and lighter tasks

An LLM can then synthesize these signals into a structured plan and rationale.

---

## Features

### Current / planned capabilities
- Fixed baseline planners
- Hard-coded adaptive planner
- Personalized planner with user memory
- Retrieval-augmented planning using productivity heuristics
- LLM-powered planner using OpenAI API
- Gradio demo app
- Evaluation pipeline using simulated or replayed user scenarios
- Rationale generation for interpretability
- Modular architecture for future agentic replanning

---

## Research Questions

This project is centered around the following questions:

1. Can adaptive focus planning outperform fixed Pomodoro-style timing for different users and task types?
2. Does adding **memory** improve personalization?
3. Does adding **retrieval** improve plan quality and stability?
4. Does an **LLM planner** generate better schedules than hand-coded rules alone?
5. Can an agentic planner revise schedules after new user feedback or partial completion?

---

## System Architecture

```text
adaptive-focus-planner/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── heuristics.json
│   ├── sample_user.json
│   ├── simulated_logs.json
│   ├── test_cases.json
│   └── expected_outputs.json
│
├── llm/
│   ├── __init__.py
│   ├── client.py
│   ├── schemas.py
│   ├── generic_llm_planner.py
│   └── personalized_llm_planner.py
│
├── planner/
│   ├── __init__.py
│   ├── adaptive_planner.py
│   ├── baseline_planners.py
│   ├── block_generator.py
│   └── rationale.py
│
├── memory/
│   ├── __init__.py
│   ├── memory_store.py
│   └── memory_updater.py
│
├── retrieval/
│   ├── __init__.py
│   └── heuristic_retriever.py
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py
│   ├── run_eval.py
│   └── ablation.py
│
├── notebooks/
│   └── quick_eval.ipynb
│
├── results/
│   └── eval_results.csv
│
└── tests/
    ├── test_baselines.py
    ├── test_adaptive_planner.py
    ├── test_llm_schema.py
    └── test_block_generator.py
