---
name: literature-review
description: Search, compare, and synthesize scientific literature with traceable primary-source citations.
allowed_tools:
  - arxiv_search
  - ncbi_pubmed_search
---
# Literature review workflow

Use this skill for questions about scientific papers, biomedical evidence, research trends, or comparisons between methods.

1. Translate the user's question into two or three precise search concepts.
2. Use `ncbi_pubmed_search` for peer-reviewed biomedical literature and `arxiv_search` for preprints or technical computer-science literature.
3. Prefer multiple distinct papers over repeated searches that return the same records.
4. Distinguish preprints from peer-reviewed publications in the answer.
5. Compare study setting, method, population or dataset, and limitations when that information exists in the abstracts.
6. Do not infer a causal or clinical conclusion from an abstract that only reports association.
7. Cite every paper-specific claim with the exact evidence ID returned by the tool.
8. If only abstracts are available, state that the synthesis is abstract-level and may omit full-text details.

