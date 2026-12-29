# LangChain chunking strategies — task runner
#
#   make test    ONE command: install deps, start Qdrant + Ollama, fetch the
#                embedding model, run every strategy end to end, print a summary
#   make help    list every target

.DEFAULT_GOAL := help
SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c

UV     := uv
QDRANT := http://localhost:6333
OLLAMA := http://localhost:11434
MODEL  := nomic-embed-text
OUT    := .test-output

# Strategies that index into Qdrant and get scored.
STRATEGIES := strategy-01-fixed \
              strategy-02-recursive \
              strategy-03-structured \
              strategy-04-token \
              strategy-05-structure-aware \
              strategy-06-semantic \
              strategy-07-parent-document

# Standalone: no vector store, but downloads a transformer on first run.
LATE := strategy-08-late-chunking

ALL := $(STRATEGIES) $(LATE)

.PHONY: help deps setup up test chunk sweep benchmark compare rag-eval rag-eval-llm \
        report ablation validate throughput coverage test-unit test-integration datasets \
        late down clean docs-check dataset-stats

help:
	@echo "LangChain chunking strategies"
	@echo ""
	@echo "  make setup     install deps, start services, fetch the embedding model"
	@echo "  make test      ONE COMMAND: services up, run every strategy, summarise"
	@echo "  make chunk     run every strategy in chunk-only mode (no services needed)"
	@echo "  make sweep     run the chunk-size / overlap tuning sweep (dev split)"
	@echo "  make benchmark compare strategies on identical questions (test split)"
	@echo "  make compare   diff the two most recent saved benchmark runs"
	@echo "  make rag-eval  end-to-end RAG evaluation (extractive answers, lexical judge)"
	@echo "  make rag-eval-llm  end-to-end RAG eval with a real chat model as generator and judge"
	@echo "  make report    robustness breakdown + overall comparison of the latest run"
	@echo "  make ablation  controlled ablation studies (size, overlap, rerank, parent, late)"
	@echo "  make validate  LLM judge vs human labels (datasets/demo/annotations/human_labels.yaml)"
	@echo "  make throughput  measure embedding throughput at several worker counts"
	@echo "  make coverage  unit tests with a coverage report (fails under 80%)"
	@echo "  make test-unit run the offline unit tests"
	@echo "  make test-integration run the live Qdrant/Ollama integration tests"
	@echo "  make datasets  list and validate benchmark datasets"
	@echo "  make dataset-stats  print generated dataset statistics (docs/DATASET_STATS.md)"
	@echo "  make docs-check  validate internal links, commands, env vars and generated stats"
	@echo "  make late      run the late-chunking example only"
	@echo "  make down      stop the services, keep their data"
	@echo "  make clean     stop the services and wipe their volumes"
	@echo ""
	@echo "Test output is kept in $(OUT)/ so a failed run can be inspected."

deps:
	@$(UV) sync --all-packages

# Bring the services up and block until both answer and the model is present.
up: deps
	@docker compose up -d
	@printf "waiting for Qdrant... "; \
	until curl -sf $(QDRANT)/healthz >/dev/null 2>&1; do sleep 1; done; echo "ready"
	@printf "waiting for Ollama... "; \
	until curl -sf $(OLLAMA)/api/tags >/dev/null 2>&1; do sleep 1; done; echo "ready"
	@if curl -s $(OLLAMA)/api/tags | grep -q $(MODEL); then \
		echo "model $(MODEL) already present"; \
	else \
		echo "fetching $(MODEL)..."; \
		docker compose --profile setup run --rm ollama-pull; \
	fi

setup: up
	@echo "setup complete: dependencies installed, services up, $(MODEL) available"

# The one command: everything above, then every strategy, then a summary table.
test: up
	@mkdir -p $(OUT)
	@failed=0; \
	for s in $(ALL); do \
		echo ""; \
		echo "=============== $$s ==============="; \
		$(UV) run $$s --mode all 2>&1 | tee $(OUT)/$$s.log | tail -8 \
			|| { echo "!! $$s FAILED — see $(OUT)/$$s.log"; failed=1; }; \
	done; \
	echo ""; \
	echo "=============== SUMMARY ==============="; \
	printf "%-26s %16s %8s\n" "strategy" "evidence hit rate" "MRR"; \
	for s in $(STRATEGIES); do \
		hit=$$(grep "hit rate" $(OUT)/$$s.log 2>/dev/null | awk '{print $$NF}'); \
		mrr=$$(grep "MRR" $(OUT)/$$s.log 2>/dev/null | awk '{print $$NF}'); \
		printf "%-26s %10s %8s\n" "$$s" "$${hit:-n/a}" "$${mrr:-n/a}"; \
	done; \
	echo ""; \
	echo "late chunking — cosine(late, standard) per document:"; \
	grep -h "cosine(late, standard)" $(OUT)/$(LATE).log 2>/dev/null || echo "  (none)"; \
	exit $$failed

# Chunking only: no Docker, no embeddings, no scoring.
chunk: deps
	@for s in $(ALL); do \
		echo ""; \
		echo "=============== $$s ==============="; \
		$(UV) run $$s --show 2; \
	done

sweep: up
	@$(UV) run chunking-sweep

# Compare strategies on identical questions (held-out test split by default).
# Each run is saved under runs/<run_id>.json + .csv with full provenance.
benchmark: up
	@$(UV) run chunking-benchmark

# Diff the two most recent saved benchmark runs (refuses incompatible ones).
compare:
	@$(UV) run chunking-compare

# End-to-end RAG evaluation: retrieval -> extractive answer -> lexical answer metrics.
rag-eval: up
	@$(UV) run chunking-rag-eval

# End-to-end RAG evaluation with a real chat model as generator and LLM-as-judge.
# Needs a chat model pulled into Ollama, e.g.:
#   docker exec chunking-ollama ollama pull qwen2.5:3b
rag-eval-llm: up
	@$(UV) run chunking-rag-eval --generator ollama --judge llm --chat-model qwen2.5:3b --json runs/rag-llm.json

# Offline unit tests: metric math and bootstrap intervals, no services needed.
test-unit:
	@$(UV) run pytest -q

# Integration tests against live Qdrant and Ollama (skip when a service is down).
test-integration:
	@$(UV) run pytest -m integration -q

# List and validate the benchmark datasets (demo + datasets/*).
datasets:
	@$(UV) run chunking-datasets --validate

# Regenerate docs/DATASET_STATS.md from the datasets themselves.
dataset-stats:
	@$(UV) run python scripts/dataset_stats.py --write docs/DATASET_STATS.md

# Validate documentation: internal links, Makefile targets, env vars, generated stats.
docs-check:
	@$(UV) run python scripts/check_docs.py
	@$(UV) run pytest -q tests/test_evaluate.py tests/test_docs.py

# Unit tests with a coverage report; fails under 80%.
coverage:
	@$(UV) run pytest -q --cov=chunking_core --cov=benchmark --cov-fail-under=80

# Reports D (robustness) and E (overall comparison) from the latest saved run.
report:
	@$(UV) run chunking-report

# Controlled ablation studies (live services required).
ablation: up
	@$(UV) run chunking-ablation

# Measure embedding throughput at several worker counts (live Ollama).
throughput: up
	@$(UV) run chunking-throughput

# Compare LLM judge verdicts with human labels (datasets/demo/annotations/human_labels.yaml).
validate:
	@$(UV) run chunking-validate --rag-report runs/rag-llm.json --labels datasets/demo/annotations/human_labels.yaml

late:
	@$(UV) run $(LATE)

down:
	@docker compose down

clean:
	@docker compose down -v
	@rm -rf $(OUT)
	@echo "services stopped, volumes and test output removed"