# QuantPricer Linux Build & Test Environment
FROM python:3.13-slim AS builder

RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY python/ ./python/
COPY LICENSE ./

RUN pip install --upgrade pip && pip install build wheel

WORKDIR /build/python
RUN python -m build

# Clean environment
FROM python:3.13-slim

RUN useradd -m -u 1000 -s /bin/bash appuser
WORKDIR /app

COPY --from=builder /build/python/dist/*.whl ./
RUN pip install *.whl && rm -f *.whl

RUN chown -R appuser:appuser /app
USER appuser

CMD ["python", "-c", "import quantpricer; print(f'QuantPricer {quantpricer.__version__}')"]
