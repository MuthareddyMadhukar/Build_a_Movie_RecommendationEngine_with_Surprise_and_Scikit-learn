# Movie Recommendation Engine

A comprehensive movie recommendation system using Collaborative Filtering (User-based, Item-based, SVD) and Content-Based Filtering.

## Features
- **Data Processing**: Automates download and preprocessing of MovieLens 100k data.
- **Multiple Models**:
  - User-Based Collaborative Filtering (k-NN)
  - Matrix Factorization (SVD)
  - Content-Based Filtering (TF-IDF on Genres)
  - Cold-Start Strategy (Popularity-based)
- **Evaluation**: RMSE, Precision@10, and NDCG@10 metrics.
- **API**: FastAPI endpoint to serve recommendations.
- **Dockerized**: Easy deployment with Docker Compose.

## Directory Structure
- `data/`: Contains raw and processed data.
- `src/`: Source code.
- `output/`: Generated recommendations and metrics.
- `docker-compose.yml`: Container orchestration.

## Getting Started

### Prerequisites
- Docker and Docker Compose

### Running the Application (Recommended)
This will download data, train models, evaluate them, and start the API server.
```bash
docker-compose up --build
```

### Accessing the API
- **Health Check**: `GET http://localhost:8000/health`
- **Recommendations**: `GET http://localhost:8000/recommendations/{user_id}`
  - Example: `curl http://localhost:8000/recommendations/1`

## Development
To run locally (requires Python 3.9+ and build tools for scikit-surprise):
1. Install dependencies: `pip install -r requirements.txt`
2. Run data processing: `python src/data_preprocessing.py`
3. Run models: `python src/models.py`
4. Run evaluation: `python src/evaluate.py`
5. Start API: `uvicorn src.api:app --reload`
