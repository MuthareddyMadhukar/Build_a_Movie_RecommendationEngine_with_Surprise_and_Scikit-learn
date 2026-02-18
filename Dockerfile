FROM python:3.9-slim

WORKDIR /app

# Install build tools for scikit-surprise
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Environment variables will be overridden by docker-compose or .env
ENV API_PORT=8000

# Expose the API port
EXPOSE 8000

# Command to allow running individual scripts or the main entrypoint
# Default command (overridden in docker-compose)
CMD ["python", "src/main.py"]
