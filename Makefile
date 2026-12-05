.PHONY: run test bench docker-build docker-run clean

PYTHON ?= python

run:
	PYTHONPATH=src $(PYTHON) -m yubi_bond_engine run --market data/sample_market_data.json --bonds data/sample_bonds.json --demand data/sample_demand_curves.json

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

bench:
	PYTHONPATH=src $(PYTHON) -m yubi_bond_engine bench --count 10000

docker-build:
	docker build -t yubi-bond-engine:latest .

docker-run: docker-build
	docker run --rm yubi-bond-engine:latest

clean:
	rm -rf __pycache__ .pytest_cache build dist *.egg-info
