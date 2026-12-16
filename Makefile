# Every setting comes from config.yaml; override with make VAR=value.
CONFIG ?= config.yaml
PYTHON ?= python
RUNS ?= runs
OUT ?= out
SETS ?= SetRef Set24 Set26 SetAll
FOLDS ?= 1 2 3 4 5 6
PERMUTATIONS ?= 1 2 3 4 5 6 7 8

.PHONY: data folds train permute evaluate figures test lint

data:
	$(PYTHON) dataloader.py --config $(CONFIG) --prepare

folds:
	$(PYTHON) dataloader.py --config $(CONFIG) --folds $(OUT)/folds.csv

train: data
	for set in $(SETS); do for fold in $(FOLDS); do \
		$(PYTHON) train.py --config $(CONFIG) --label-set $$set --fold $$fold --out $(RUNS) || exit 1; \
	done; done

permute: data
	for set in $(SETS); do for perm in $(PERMUTATIONS); do for fold in $(FOLDS); do \
		$(PYTHON) train.py --config $(CONFIG) --label-set $$set --fold $$fold --permutation $$perm --out $(RUNS) || exit 1; \
	done; done; done

evaluate:
	$(PYTHON) evaluate.py --config $(CONFIG) --runs $(RUNS) --out $(OUT) \
		--steps scores,features,embedding,attention

figures:
	for n in 3 4 5 6 7 8; do $(PYTHON) figure_$$n.py --config $(CONFIG) --out $(OUT) || exit 1; done

test:
	$(PYTHON) -m pytest -q

lint:
	ruff check . && ruff format --check .
