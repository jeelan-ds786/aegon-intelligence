.PHONY: bootstrap lint typecheck test evaluate-generation evaluate-retrieval evaluate-safety generate-tool-catalog check serve serve-web

UV := $(shell python3 -c 'import site; print(site.USER_BASE + "/bin/uv")')

bootstrap:
	python3 -m pip install --user "uv==0.8.22"
	corepack enable pnpm
	corepack install
	"$(UV)" sync --frozen --all-packages --dev
	pnpm install --frozen-lockfile
	.venv/bin/pre-commit install

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .
	pnpm lint

typecheck:
	.venv/bin/pyright
	pnpm typecheck

test:
	.venv/bin/pytest
	pnpm test

evaluate-generation:
	.venv/bin/python -m evaluations.generation.runner \
		--dataset evaluations/generation/dataset \
		--output-dir evaluations/results \
		--profile ci \
		--limit 20 \
		--baseline evaluations/results/generation-baseline.json

evaluate-retrieval:
	.venv/bin/python -m evaluations.retrieval.runner \
		--dataset evaluations/retrieval/dataset \
		--output-dir evaluations/results \
		--baseline evaluations/results/retrieval-baseline.json

evaluate-safety:
	.venv/bin/python -m evaluations.safety.runner \
		--dataset evaluations/safety \
		--output evaluations/results/safety.json

check: lint typecheck test

generate-tool-catalog:
	.venv/bin/python -m aegon_api.capabilities.catalog > docs/tools/catalog.md

serve:
	.venv/bin/aegon-api

serve-web:
	@echo "Web application implementation is intentionally deferred."