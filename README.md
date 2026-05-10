# Adaptive Focus Planner

A closed-loop agent that recommends personalized focus/break schedules
by combining an LLM, per-user session memory, and retrieval-augmented
generation over a corpus of academic productivity papers.

Built for STATGR 5293 (GenAI), Columbia University.
**Authors**: Yi-Ting Chen, Zhen Niu.

---

## What it does

Traditional focus timers (Pomodoro 25/5, fixed 50/10) ignore the user.
This planner generates the next 3 focus/break blocks personalized to:

- the user's **task type** (coding / writing / reading / admin),
- their **work-block position** in the day (first / middle / late / night),
- their **energy**, **task difficulty**, **urgency**, and **last
  outcome** (completed / interrupted / extended / abandoned),
- their **stored memory** of past sessions (per-cell focus + break
  statistics, with confidence weighting),
- and **retrieved evidence** from 32 papers on attention, recovery,
  and microbreaks.

After each session the user reports what actually happened. The agent
appends the session to its log, updates the user's memory, and (if a
block was interrupted or the delta from plan was large) revises the
remaining blocks — including absorbing long interruptions as ad-hoc
breaks rather than double-counting rest.

---

## Architecture

The system is structured as a **closed-loop agent**. Every plan goes
through:

```
       ┌──────────────────────────────────────────────────────────┐
       │ USER CONTEXT                                             │
       │ user_id, task, time_of_day, energy, difficulty, urgency  │
       └─────────────────────────┬────────────────────────────────┘
                                 ▼
                     ┌────────────────────┐
                     │  1. PERCEIVE       │
                     └─────────┬──────────┘
            ┌──────────────────┼──────────────────┐
            ▼                                     ▼
   ┌────────────────────┐               ┌──────────────────────┐
   │  TOOL: MEMORY      │               │  TOOL: RAG           │
   │  2. RECALL         │               │  3. RESEARCH         │
   │  per-user, per-    │               │  embeddings over     │
   │  cell focus mean,  │               │  32 productivity     │
   │  std, n_eff        │               │  papers (893 chunks) │
   └─────────┬──────────┘               └──────────┬───────────┘
             └─────────────────┬───────────────────┘
                               ▼
                     ┌────────────────────┐
                     │  4. DECIDE         │
                     │  gpt-4.1-mini      │
                     │  confidence-aware  │
                     │  prompt + self-    │
                     │  check validator   │
                     └─────────┬──────────┘
                               ▼
                          PLAN (3 blocks)
                               ▼
                     ┌────────────────────┐
                     │  5. ACT (user runs │
                     │     block 1)       │
                     └─────────┬──────────┘
                               ▼
                     ┌────────────────────┐
                     │  6. OBSERVE +      │
                     │     LEARN          │
                     │  log + update mem  │
                     └─────────┬──────────┘
                               ▼
                     ┌────────────────────┐
                     │  7. REVISE         │
                     │  light-touch if    │
                     │  small delta;      │
                     │  regenerate if not │
                     └─────────┬──────────┘
                               └──> back to PERCEIVE
```

`agent_loop.py:FocusPlannerAgent` exposes this loop as a single class:
`perceive() / recall() / research() / decide() / revise() / plan() /
step()`. Each method calls one existing module — the agent class is a
clean façade over the components in `memory/`, `retrieval/`, `llm/`,
and `planner/`.

---

## Quickstart

```bash
# 1. Install (Python 3.10+)
pip install -r requirements.txt
# Or, for the test/lint tooling too:
pip install -r requirements-dev.txt

# 2. Set your OpenAI key (the LLM-based variants need it)
export OPENAI_API_KEY=sk-...
# or put it in a .env file -- python-dotenv loads it automatically

# 3. Seed the demo memory from the real session data
python -m scripts.seed_demo_memory

# 4. Launch the Gradio app
python app.py
```

The app opens at `http://127.0.0.1:7860`. Use the **Demo Preset**
dropdown to load one of five pre-configured scenarios (e.g.
"u05 — reading at night, normal").

To run **without** an API key, all LLM-based variants will fall back
to the deterministic adaptive planner, with a clear note in the
rationale explaining what fell back and why.

---

## Repository layout

```
.
├── app.py                       # Gradio UI (entry point)
├── agent_loop.py                # FocusPlannerAgent façade
├── config.py                    # Paths + model defaults
├── requirements.txt
│
├── planner/                     # Plan generation
│   ├── baseline_planners.py     # fixed_25, fixed_50, rule_based
│   ├── adaptive_planner.py      # hard-coded personalization with soft blending
│   ├── replanning_agent.py      # block-by-block replanning + interruption-as-break
│   ├── block_generator.py       # plan formatting helpers
│   ├── rationale.py             # rule-based rationales (non-LLM)
│   └── planner_orchestrator.py  # runs all planner variants in parallel
│
├── llm/                         # LLM ablation variants
│   ├── client.py                # OpenAI client + key handling
│   ├── personalized_llm_planner.py  # llm_only / llm_memory / llm_retrieval / llm_full
│   ├── plan_validator.py        # self-check: regenerates if structure is bad
│   └── schemas.py               # JSON schema for the LLM response
│
├── memory/                      # Per-user session history
│   ├── memory_store.py          # read API
│   └── memory_updater.py        # append session, recompute structured memory
│
├── retrieval/                   # RAG over productivity papers
│   ├── embed_index.py           # text-embedding-3-small over chunked corpus
│   └── retriever.py             # query construction + retrieval w/ debug
│
├── ingestion/                   # Knowledge corpus pipeline
│   ├── pdf_to_txt.py            # pypdf -> .txt
│   ├── normalizers.py
│   ├── chunker.py               # sentence-aware, heading-detecting chunking
│   ├── loaders.py
│   └── build_corpus.py
│
├── evaluation/                  # Three eval harnesses + metrics
│   ├── metrics.py               # focus MAE, completion rate, etc.
│   ├── break_quality.py         # break-in-range scoring + real-data break MAE
│   ├── rationale_quality.py     # cite_rate / specificity / grounding scores
│   ├── synthetic_users.py       # 5 hand-tuned archetypes
│   ├── real_derived_users.py    # SimulatedUsers built from real session profiles
│   ├── simulator.py             # fake-outcome simulator for synthetic eval
│   ├── replay.py                # chronological replay framework
│   ├── run_evaluation.py        # synthetic eval (5 archetypes x N days)
│   ├── run_real_evaluation.py   # leave-one-out on real session data
│   └── run_real_derived_evaluation.py  # synthetic-style eval w/ real-shaped users
│
├── utils/
│   ├── vocabulary.py            # TASK_TYPES, WORK_BLOCK_POSITIONS, defaults
│   ├── text_cleaning.py
│   └── io.py
│
├── data/
│   ├── sample_user.json         # per-user memory state (seeded from real data)
│   ├── user_sessions.json       # active session log
│   ├── real_user_sessions.json  # 49 sessions from 14 real respondents
│   ├── real_user_sessions_other.json
│   ├── real_user_id_map.json
│   ├── heuristics.json          # short rule-based guidance snippets
│   ├── processed/
│   │   ├── processed_chunks.json   # 893 sentence-aligned chunks
│   │   └── chunk_embeddings.json   # cached embeddings (lazy-built)
│   └── raw_knowledge/           # 32 academic papers (PDF + extracted .txt)
│
├── scripts/
│   ├── build_rag.py             # PDF -> chunks -> embeddings pipeline
│   ├── clean_real_user_sessions.py  # data-cleaning step
│   ├── seed_demo_memory.py      # populate sample_user.json from real data
│   ├── demo_u05.py              # text-only demo walkthrough
│   └── demos/                   # standalone smoke-test scripts
│
└── tests/                       # 184 pytest tests covering all modules
```

---

## Running the evaluation

There are three eval harnesses, answering different questions:

```bash
# 1. Synthetic eval -- 5 hand-tuned user archetypes, M days x N sessions/day
python -m evaluation.run_evaluation --skip-llm
python -m evaluation.run_evaluation             # includes LLM ablation

# 2. Real-data eval -- chronological leave-one-out on 49 real sessions
python -m evaluation.run_real_evaluation --skip-llm
python -m evaluation.run_real_evaluation        # includes LLM ablation

# 3. Real-derived synthetic eval -- 7 SimulatedUsers built from real
#    profiles, run through the synthetic harness for higher statistical
#    power than the 25 real predictions
python -m evaluation.run_real_derived_evaluation --skip-llm
```

Each writes to `data/eval_runs/`, `data/eval_real_runs/`, or
`data/eval_real_derived_runs/` respectively (gitignored).

**Headline metrics** (from the real-data eval):

| Metric              | What it measures |
|---------------------|-----------------|
| `mae_focus_minutes` | mean abs. error of recommended focus vs. real |
| `mae_break_minutes` | same for break (over the ~12 sessions w/ valid break data) |
| `break_in_range_rate` | structural sanity: is the break length appropriate for the focus length? |
| `counterfactual_completion_rate` | % of predictions where the recommended focus would have been sustainable (within +5 min of actual) |

**Headline finding**: Fixed-timer baselines get **0%** break-in-range
because their 5/10/15-min breaks are tied to a fixed focus length, not
to the recommended one. The personalized planner gets **28%** in-range
— a clear win on a metric where fixed timers structurally cannot
compete.

---

## LLM ablation

The orchestrator runs four variants of the same `gpt-4.1-mini`-based
planner, with the same prompt scaffolding and only the inputs varying:

| Variant         | Memory? | Retrieval? |
|----------------|--------|-----------|
| `llm_only`      | no     | no        |
| `llm_memory`    | yes    | no        |
| `llm_retrieval` | no     | yes       |
| `llm_full`      | yes    | yes       |

The LLM gets a **confidence-aware prompt**: when memory is available
and `n_eff >= 4.0`, the prompt tells the LLM to trust the stored value
strongly; when `n_eff < 1.0`, the prompt says "very low confidence,
treat as a weak prior".

The plan goes through a **self-check validator** (`llm/plan_validator.py`)
that checks block count, focus/break bounds, task name match, and
break-in-range. If validation fails, the agent regenerates **once**
with the specific issues fed back into a corrective prompt.

---

## Research questions and how they're answered

The proposal asked five questions. The repo addresses them as follows:

1. **Can adaptive planning outperform fixed timers?**
   `evaluation/run_real_evaluation.py` compares `fixed_25`, `fixed_50`,
   `rule_based`, `hardcoded_personalized`, and 4 LLM variants on real
   data. On break-quality the personalized planners win cleanly; on
   focus MAE the comparison is tied because of data sparsity per user
   (a population effect, discussed honestly).

2. **Does memory improve personalization?**
   Compare `llm_only` vs. `llm_memory` in the eval table.

3. **Does retrieval improve quality?**
   Compare `llm_only` vs. `llm_retrieval`. The
   `evaluation/rationale_quality.py` module also scores `cite_rate`,
   `specificity`, and `grounding` of the rationale text.

4. **Does the LLM beat hand-coded rules?**
   Compare `hardcoded_personalized` vs. the LLM variants. With our
   sample size, none of the differences reach significance.

5. **Can the agent revise after feedback?**
   Yes — `planner/replanning_agent.py` does light-touch revision when
   the user mostly hit target, full regeneration otherwise. Includes
   interruption-as-break absorption (long interruptions count as
   already-taken breaks) and energy decay tracking.

---

## Demo

Two demo guides are included:

- **`RECORDED_DEMO_GUIDE.md`** — verbatim script for a 5-minute
  recorded video demo, with rubric coverage map.

The Gradio UI (`app.py`) has a **Demo Preset** dropdown for one-click
context switching during the demo, an **Interruption Length** slider
for the replanning tab to demonstrate the interruption-as-break
feature, and a **Reset memory to startup snapshot** button so demos
are repeatable.

`scripts/demo_u05.py` is a text-only demo walkthrough — useful when
you want to show the agent loop firing without launching a UI.

---

## Tests

```bash
pytest tests/
# 184 passed
```

Coverage includes: planners, memory aggregation, RAG retriever,
chunker, evaluation metrics, plan validator, the agent loop façade,
and the replanning agent's interruption-as-break / energy-decay /
time-of-day-drift logic.

---

## Limitations and honest framing

- **Data quantity is the bottleneck.** With 19 LLM-variant predictions
  per condition, our ablation cannot distinguish memory-only from
  retrieval-only — they're within 1 minute of each other on focus MAE.
  The personalized planner doesn't yet beat rule-based on focus MAE
  for the same reason; with more sessions per user, it should.

- **Real users averaged 65 min focus**, well above our planners' 60-min
  default cap. All planners systematically under-recommend on this
  population. Worth raising the cap (or making it user-configurable)
  in a follow-up.

- **Rationale quality scoring is automatic**, not human-rated. The
  three sub-scores (cite_rate, specificity, grounding) are heuristics,
  not ground truth. Useful for relative comparison between variants;
  not a substitute for human ratings on absolute quality.

---

## Acknowledgments

Knowledge corpus: 32 papers on attention, microbreaks, sustained
focus, and recovery. See `data/raw_knowledge/` for the full list.

Real session data: 14 respondents (Columbia students) over a 1-week
collection period. See `data/real_user_id_map.json` for the
de-identified mapping.
