FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy sympy

RUN useradd -m -s /bin/bash sandbox
USER sandbox
WORKDIR /home/sandbox

# Containers are ephemeral — no persistent state.
# Network is disabled at runtime by the worker (--network=none).
