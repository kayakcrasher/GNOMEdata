# GNOMEdata
 working, deployable business document assistant

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q
python -m uvicorn app.main:app --port 8001   # GNOMEagents looks here by default
```

### Add a document to a collection

```bash
curl -X POST localhost:8001/api/documents -H 'content-type: application/json' -d '{
  "collection_id": "default",
  "source_name": "services.txt",
  "text": "We install metal roofing and asphalt shingles. Free inspections within 48 hours."
}'
```

Sending the same `source_name` again replaces that document. Each collection
is stored separately in `data/collections/<collection_id>.db`.

### Ask a question

```bash
curl -X POST localhost:8001/api/query -H 'content-type: application/json' -d '{
  "question": "Do you install metal roofs?",
  "collection_id": "default"
}'
```

The response holds `answer` (the best-matching passage, or `""` when nothing
matches), `evidence` (passages with `source_name` and `score`), `facts` and
`online_used`. Answers only come from stored documents: no language model is
involved, and online lookup is not implemented.

### Search modes

- **Keyword (default, no setup):** BM25 ranking with light stemming
  ("roofs" matches "roofing") and a small list of business synonyms
  ("guarantee" also finds "warranty"), in `app/rag/lexical.py`. Pure
  Python, so it runs on a phone.
- **Semantic + keyword:** set `HUGGINGFACE_TOKEN` (and optionally
  `GNOMEDATA_EMBEDDING_MODEL`) before adding documents. Vector and keyword
  rankings are then merged with reciprocal rank fusion.

`tests/data/retrieval_benchmark.json` holds sample documents and questions
with the right answer for each; `tests/test_lexical.py` checks retrieval
stays at least as good as now (top result correct for 10/10 dev questions
and 7/8 held-out questions; before BM25: 4/10 and 6/8). Add your own
questions there when you change search.

### Environment variables

| Variable | Default |
|---|---|
| `GNOMEDATA_ENV` | `development` |
| `GNOMEDATA_DATA_DIR` | `data` |
| `GNOMEDATA_MAX_UPLOAD_MB` | `10` |
| `GNOMEDATA_CHUNK_SIZE` / `GNOMEDATA_CHUNK_OVERLAP` | `800` / `120` |
| `HUGGINGFACE_TOKEN` | unset (keyword search only) |
