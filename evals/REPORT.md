# Evaluation report

Checked on 2026-08-21 against the configured real model and live scholarly APIs.

## Final gate

| Case | Result | Latency | Turns | Retrieval tools | Citations | Fallback |
|---|---:|---:|---:|---|---:|---:|
| RAG definition + foundational paper | Pass | 8.084s | 2 | arXiv | 1 | No |
| Earliest indexed hyaluronic-acid papers | Pass | 11.121s | 2 | PubMed | 6 | No |
| Cross-domain agentic RAG comparison | Pass | 39.911s | 3 | arXiv + PubMed (parallel calls) | 16 | No |
| Direct unsourced explanation | Pass | 11.621s | 1 | None | 0 | No |

Overall: **4/4 passed**. Every case met completion, routing, citation, no-fallback, latency-budget, and no-budget-failure requirements.

## Optimization notes

- The original failure path ended with `Agent turn budget exceeded (8)` and an HTTP failure. The harness now reserves completion capacity and always emits a terminal answer/result event.
- Before routing and validator fixes, representative literature cases took roughly 97–147 seconds and could repeatedly query overlapping sources. The final single-source cases complete in roughly 8–11 seconds in this run.
- PubMed `oldest` queries use a bounded early-year window and local ascending sort. OpenAlex temporal queries sort a relevance-ranked candidate set instead of the entire corpus by date.
- Numeric citation validation now compares normalized values and source metadata, avoiding repair loops caused by formatting differences or dates stored outside abstracts.

Run the gate with:

```bash
uv run python scripts/run_evals.py
```
