FROM python:3.11-slim

WORKDIR /sandbox

# Minimal toolchain for running generated code
RUN pip install --no-cache-dir pytest pytest-cov ruff mypy bandit

# Non-root user for safety
RUN useradd -m -u 1000 agent
USER agent

CMD ["python", "-c", "print('sandbox ready')"]
