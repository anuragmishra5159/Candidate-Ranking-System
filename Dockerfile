# Dockerfile for India Runs Candidate Ranking System
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy pyproject.toml to install dependencies first
COPY pyproject.toml .
# Setup an empty package dir so setuptools doesn't fail installing local package
RUN mkdir ranker && touch ranker/__init__.py

# Install dependencies including the package in editable mode
RUN pip install --no-cache-dir -e .

# Copy the rest of the application files
COPY . .

# Run the submission by default when starting the container
CMD ["python", "rank.py"]
