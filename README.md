# Youth Housing Finance Assistant: Streamlit + LangGraph

English | [한국어](README.ko.md)

## Getting Started
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Structure
- `models.py`      : State schema (`ChatAgentState`) + loan product constant tables
- `calc_engine.py` : Budget estimation / hard filter / semantic matching / loan screening / condition relaxation / opportunity cost comparison, all in pure Python (no LLM involved)
- `data.py`        : Listing DB combining 30 dummy listings (Seongbuk/Gwanak/Mapo) with 60 Jongno-gu actual transaction records (`real_data.py`)
- `real_data.py`   : Loader for team-shared data: Jongno-gu transactions → `Listing`, 100 personas → `FinanceInfo` (for QA)
- `regions.py`     : Seoul's 25 districts + adjacency based on actual administrative boundary polygons
- `graph.py`       : LangGraph `StateGraph` (2 interrupts: budget/lease type confirmation, preference slot filling)
- `app.py`         : Streamlit frontend (MyData lookup demo → drives the graph with `Command(resume=...)`)

## Flow
MyData lookup (select a customer ID, demo) → ① Confirm financial information
→ ② Budget confirmation and lease type interrupt → ③ Preference slot-filling interrupt
→ ④ SQL hard filter → ⑤ Semantic filter (embeddings)
→ ⑥a Matching + two upsell paths (jeonse deposit loan / monthly rent loan) / ⑥b Re-search with relaxed conditions (at most once) → ⑥c Fallback
→ ⑦ Final report (matches / loan simulation / opportunity cost comparison / relaxation suggestions on no_match)

## Why LangGraph?

"The code just runs step by step, so why use LangGraph?" The answer lies **not in sequential execution
itself, but in three non-linear elements that actually exist in this graph: branches, loops and interrupts**.

| Element | Where in the code | Why `if` statements alone are not enough |
|---|---|---|
| **Branch** | `route_after_filter()`: branches to `case1_kb_match_node` / `case2_kb_expand_node` based on matching results (+ whether upsell candidates exist) | The branch itself could be an `if` statement. However, **whichever path is taken, state from several steps such as `preference` / `retry_count` / `matched_listings` must be carried along in a single State schema**, and LangGraph tracks these state transitions explicitly at the node level. |
| **Loop** | The edge `case2_kb_expand_node → route_after_expand() → search_housing_node`, limited to 2 retries by `retry_count` | After relaxing conditions, execution must **re-enter** the search pipeline (④–⑤), keeping the already confirmed `finance_info` and changing only `preference`. Edge definitions alone express this re-entry, with no separate logic. |
| **Interrupt** | `interrupt()` inside `recommend_budget_node` (budget/lease type confirmation) and `collect_preference_node` (preference slot filling) | Graph execution **pauses midway, saves the State at that point to a checkpointer, waits for user input, and resumes from exactly that point**. This is a core LangGraph feature; sequential code would require implementing state save/restore by hand. |

In addition, clicking "Adjust and search again" on a no_match report does not start a new session. It rewinds
the checkpoint to a specific node with `update_state(as_node=...)` and re-runs, which is also hard to implement
naturally without a checkpointer.

> In short, LangGraph is justified not by "there are steps" but by the requirement that **branches, loops,
> interrupts and state re-entry/resumption all be managed consistently through one State schema**.
> (See section 2.4 of `TECHNICAL_SPEC.md` for details.)

## Data Sources
- Listings: 30 dummy (fictional) listings + 60 Jongno-gu actual transaction records (Ministry of Land, Infrastructure and Transport public data sample; the 15 most recent per housing type, sampled with `filter_jongno.py`)
- Personas: 100 entries in `customer_persona.csv`, used only for graph smoke tests and not exposed in the service UI
- District adjacency: computed by testing with shapely whether boundaries touch, using GeoJSON from GitHub `southkorea/seoul-maps` (not an approximation)

## Notes
- There is no LLM natural-language parsing node. Free-text conditions are handled by hybrid semantic matching
  based on local `sentence-transformers` (`jhgan/ko-sroberta-multitask`) embeddings
  (regex-based negation splitting + cosine similarity).
- All monetary calculations, including loan screening, DSR and opportunity cost comparison, are 100% deterministic Python functions (no LLM, to prevent hallucination).
- See `TECHNICAL_SPEC.md` for the detailed architecture, design rationale and known limitations.
