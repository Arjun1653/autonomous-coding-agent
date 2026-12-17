FROM python:3.11-slim

WORKDIR /sandbox

# Minimal toolchain for running generated code
RUN apt-get update && apt-get install -y --no-install-recommends nodejs npm \
    && rm -rf /var/lib/apt/lists/*
RUN npm install --global eslint@9 typescript@5
RUN pip install --no-cache-dir pytest pytest-cov ruff mypy bandit 'mutmut>=2.5,<3'

# Non-root user for safety
RUN useradd -m -u 1000 agent
USER agent

CMD ["python", "-c", "print('sandbox ready')"]
