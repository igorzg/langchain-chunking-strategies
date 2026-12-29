# Human labels

`human_labels.yaml` is the store for **human** relevance grades and judge
verdicts. It starts empty — the dataset's grades are seeded and the LLM judge is
unvalidated until a person fills this in.

Shape (YAML; a `.json` file is still read):

```yaml
source: human
grades:
  <query_id>:
    <passage_id>: 0
verdicts:
  <query_id>:
    faithfulness: 0
    completeness: 0
    relevance: 0
```

- `grades`: 0–3 per passage (`relevant_passages[].id`), see the dataset.
- `verdicts`: 0–5 per dimension, for the query ids in a `chunking-rag-eval --judge llm`
  report; each query id is that report's `details[].query_id`.

Then:

```bash
uv run chunking-validate --rag-report runs/rag-llm.json --labels datasets/demo/annotations/human_labels.yaml
uv run chunking-validate --apply-grades --labels datasets/demo/annotations/human_labels.yaml --out /tmp/annotated.yaml
```

## Draft

No draft is shipped. `chunking-validate --write-draft <path>` can build a
model-drafted starting point (seeded grades + LLM verdicts) at any path: it is
marked `"source": "model-drafted"` and `chunking-validate` warns that agreement
against it is circular. Review a draft, correct it, and copy confirmed rows into
`human_labels.yaml`.

```bash
uv run chunking-validate --write-draft /tmp/draft_labels.yaml \
    --dataset datasets/demo/queries.yaml --rag-report runs/rag-llm.json
```
