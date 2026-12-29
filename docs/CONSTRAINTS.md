# Notes and constraints

- **Chunks carry integrity metadata.** After splitting, every chunk is stamped with
  `doc_id`, a deterministic `chunk_id` (`<doc>:<index>:<hash12>`), `chunk_index`,
  `parent_id` (`null` for single-level chunking; the parent-document strategy
  links every child to its parent's `chunk_id`), `created_at` (UTC),
  `strategy`, `config`, `content_hash`
  (SHA-256), `token_count`, best-effort `start_char`/`end_char` (‑1 when a splitter
  rewrites text, e.g. JSON or header-stripping), and `section_hierarchy`. This survives
  indexing — verified as a full round-trip through Qdrant.
- **`qdrant-client` is capped below 1.16** by `langchain-qdrant` 1.2.0, so the compose
  file pins the Qdrant *server* to `v1.15.5` to match. Do not bump the server image
  without checking the client constraint.
- **Semantic chunking lives in `langchain-experimental`**, whose repository is archived.
  The version is pinned; the package still installs and runs alongside
  `langchain-core` 1.9.8.
- **Late chunking has no LangChain splitter**, because it happens inside the embedding
  step. It needs a model that exposes *token* embeddings, and Ollama's embed endpoint
  returns only pooled vectors — so example 08 runs a small local transformer
  (`all-MiniLM-L6-v2`) directly. Its standalone mode compares, per chunk, the vector
  pooled out of the whole-document embedding against the vector from embedding the chunk
  alone. Its benchmark mode pools those late vectors into an in-memory cosine index and
  retrieves against it, since the precomputed vectors cannot go through Qdrant's
  embedding interface. `all-MiniLM-L6-v2` has a 512-token position limit, so a document
  longer than that (the guide PDF is ~4.8k tokens) is encoded in overlapping-free
  windows that each fit, with offsets shifted back to document coordinates so a chunk
  span still maps onto the right tokens.
- **`HTMLHeaderTextSplitter` needs `beautifulsoup4`**, which `langchain-text-splitters`
  does not declare. Example 05 adds it.
- The header splitters build fresh documents and drop the original metadata, so example
  05 copies `source` and `kind` back onto each section to keep chunks citable.
- **Relative chunk sizes differ by strategy**: `04-token-based` counts `--chunk-size`
  and `--overlap` in tokens, every other strategy in characters.
- **Dataset grades are seeded** (primary 3, supporting 2) and relevance is span
  containment; they are not human judgments, so graded NDCG is indicative.
