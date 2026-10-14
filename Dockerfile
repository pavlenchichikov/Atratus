FROM python:3.11-slim

WORKDIR /app

# System deps for h5py, lxml, scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential libhdf5-dev libxml2-dev libxslt1-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: run the web UI
EXPOSE 8000
CMD ["uvicorn", "webapp:app", "--host", "0.0.0.0", "--port", "8000"]
