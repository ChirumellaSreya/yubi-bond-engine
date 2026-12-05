FROM python:3.13.5-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install pinned runtime & verification dependencies
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir --require-hashes=false -r requirements.lock

COPY src/ ./src/
COPY tests/ ./tests/
COPY data/ ./data/
COPY README.md SUBMISSION.md Makefile ./

RUN pip install --no-cache-dir --no-deps .

# Default one-command end-to-end execution
CMD ["python", "-m", "yubi_bond_engine", "run", "--market", "data/sample_market_data.json", "--bonds", "data/sample_bonds.json", "--demand", "data/sample_demand_curves.json"]
