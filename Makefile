# LangChain chunking strategies — task runner
#
#   make test    ONE command: install deps, start Qdrant + Ollama, fetch the
#                embedding model, run every strategy end to end, print a summary
#   make help    list every target

.DEFAULT_GOAL := help
SHELL := /bin/bash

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

.PHONY: help deps up test chunk sweep late down clean

help:
	@echo "LangChain chunking strategies"
	@echo ""
	@echo "  make setup     install deps, start services, fetch the embedding model"
	@echo "  make test      ONE COMMAND: services up, run every strategy, summarise"
	@echo "  make chunk     run every strategy in chunk-only mode (no services needed)"
	@echo "  make sweep     run the chunk-size / overlap tuning sweep (dev split)"
	@echo "  make benchmark compare strategies on identical questions (test split)"
	@echo "  make test-unit run the offline unit tests"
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
benchmark: up
	@$(UV) run chunking-benchmark

# Offline unit tests: metric math and bootstrap intervals, no services needed.
test-unit:
	@$(UV) run pytest -q

late:
	@$(UV) run $(LATE)

down:
	@docker compose down

clean:
	@docker compose down -v
	@rm -rf $(OUT)
	@echo "services stopped, volumes and test output removed"