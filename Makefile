PYTHON ?= .venv/bin/python
HEALTH_HABITS_IMAGE ?= health-habits:0.1.0
export HEALTH_HABITS_IMAGE

.PHONY: install data train all test clean image kfp-compile kfp-submit

install:
	python3 -m venv .venv
	$(PYTHON) -m pip install -e ".[dev]"

data:
	$(PYTHON) -m health_habits generate-data --force

train:
	$(PYTHON) -m health_habits train

all:
	$(PYTHON) -m health_habits all

test:
	$(PYTHON) -m pytest

image:
	docker build -t $(HEALTH_HABITS_IMAGE) .

kfp-compile:
	$(PYTHON) -m health_habits.kubeflow.runner compile

kfp-submit:
	$(PYTHON) -m health_habits.kubeflow.runner submit --experiment health-habits

clean:
	rm -rf artifacts data/processed .pytest_cache build *.egg-info src/*.egg-info
