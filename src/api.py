from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import os
from surprise import SVD, Reader, Dataset
import pickle

app = FastAPI()

DATA_DIR = 'data'
PROCESSED_FILE = os.path.join(DATA_DIR, 'processed_movies.csv')
MODEL_FILE = os.path.join('output', 'svd_model.pkl')

# Global variables to hold model and data
svd_model = None
movies_df = None
cold_start_recs = None

class Recommendation(BaseModel):
    movie_id: int
    title: str
    estimated_rating: float = None

@app.on_event("startup")
def load_resources():
    global svd_model, movies_df, cold_start_recs
    
    # Load Data
    if os.path.exists(PROCESSED_FILE):
        movies_df = pd.read_csv(PROCESSED_FILE)
    else:
        print(f"Warning: {PROCESSED_FILE} not found.")

    # Load SVD Model
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, 'rb') as f:
            svd_model = pickle.load(f)
        print("SVD model loaded from disk.")
    else:
        print("SVD model not found on disk. Training now...")
        train_model()
        
    # Pre-calculate cold-start recommendations
    if movies_df is not None:
        movies_stats = movies_df.groupby('movie_id').agg({'rating': ['mean', 'count'], 'title': 'first'}).reset_index()
        movies_stats.columns = ['movie_id', 'average_rating', 'rating_count', 'title']
        cold_start_recs = movies_stats.sort_values(by=['average_rating', 'rating_count'], ascending=[False, False]).head(10)

def train_model():
    global svd_model, movies_df
    if movies_df is None:
        return # Cannot train
    
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(movies_df[['user_id', 'movie_id', 'rating']], reader)
    trainset = data.build_full_trainset()
    
    svd_model = SVD(random_state=42)
    svd_model.fit(trainset)
    print("SVD model trained.")
    
    # Save model?
    # with open(MODEL_FILE, 'wb') as f:
    #     pickle.dump(svd_model, f)

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int):
    global svd_model, movies_df, cold_start_recs
    
    if movies_df is None:
        raise HTTPException(status_code=503, detail="Data not available")
        
    # Check if user exists in the dataset
    user_exists = user_id in movies_df['user_id'].unique()
    
    recommendations = []
    
    if user_exists and svd_model:
        # Generate SVD recommendations
        # Get list of all movie IDs
        all_movie_ids = movies_df['movie_id'].unique()
        
        # Get movies user has already rated
        user_seen_movies = movies_df[movies_df['user_id'] == user_id]['movie_id'].tolist()
        
        # Predict validation for all other movies
        predictions = []
        for movie_id in all_movie_ids:
            if movie_id not in user_seen_movies:
                est = svd_model.predict(user_id, movie_id).est
                predictions.append((movie_id, est))
        
        # Sort and take top 10
        predictions.sort(key=lambda x: x[1], reverse=True)
        top_10 = predictions[:10]
        
        # Format response
        for movie_id, est in top_10:
            title = movies_df[movies_df['movie_id'] == movie_id]['title'].iloc[0]
            recommendations.append({
                "movie_id": int(movie_id),
                "title": title,
                "estimated_rating": float(est)
            })
            
    else:
        # Cold start
        if cold_start_recs is not None:
            for _, row in cold_start_recs.iterrows():
                recommendations.append({
                    "movie_id": int(row['movie_id']),
                    "title": row['title'],
                    "estimated_rating": float(row['average_rating']) # Using avg rating as estimate
                })
    
    return {
        "user_id": user_id,
        "recommendations": recommendations
    }
