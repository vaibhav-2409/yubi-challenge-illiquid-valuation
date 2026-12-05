# Yubi Challenge - Illiquid Asset Valuation & Uncertainty Calibration
# One-command execution routine. `make run` builds and runs end-to-end on
# sample evaluation data in well under 3 minutes.

IMAGE := yubi-illiquid-valuation:latest

.PHONY: run build docker-build docker-run test lint clean install

## Local one-command run (requires Python 3.12 + pinned deps installed)
run:
	python -m yubivaluation.cli price --seed 7 --alpha 0.10 --n-illiquid 60 --output artifacts/valuation_report.json

## Install pinned dependencies and the package (editable)
install:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt
	python -m pip install -e .

## Containerised one-command run (build + run end-to-end)
docker-build:
	docker build -t $(IMAGE) .

docker-run: docker-build
	docker run --rm $(IMAGE)

## Run the automated invariant + calibration test suite
test:
	python -m pytest

clean:
	rm -rf artifacts __pycache__ .pytest_cache src/*.egg-info
