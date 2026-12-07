# Common tasks. `make reproduce` needs no network and no API key.
PYTHON ?= python
RXC := data/ReactionClassifier/src/reactionclassifier/data

.PHONY: install test lint format reproduce data cartridges tasks smoke

install:
	$(PYTHON) -m pip install -e ".[bench,dev]"

test:
	$(PYTHON) -m pytest

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff check --fix src tests
	ruff format src tests

# Grade the shipped raw model outputs and regenerate every figure.
reproduce:
	kcp-bench reproduce

# Rebuild cartridges and task suites from the pinned public sources.
data: cartridges tasks

data/chebi.owl data/ReactionClassifier:
	scripts/fetch_data.sh

data/acidbase_dual.jsonl: data/chebi.owl
	$(PYTHON) -m kcp.datasets.acidbase_dual

cartridges: data/acidbase_dual.jsonl data/ReactionClassifier
	$(PYTHON) -m kcp.builder.acidbase
	kcp-builder from-rxclass --taxonomy $(RXC)/taxonomy.json --templates $(RXC)/class_to_templates.json \
	  --out cartridges/rxclass-core --id rxclass-core --skip-consistency

tasks: cartridges
	$(PYTHON) -m kcp.datasets.acidbase_tasks
	$(PYTHON) -m kcp.datasets.name_equivalences
	$(PYTHON) -m kcp.datasets.rxclass_multihop

# Two items per benchmark and arm through the live API (needs KCP_API_KEY).
smoke:
	kcp-bench run --smoke --out results/smoke
