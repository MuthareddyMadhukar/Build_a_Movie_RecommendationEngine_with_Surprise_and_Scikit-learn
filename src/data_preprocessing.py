import os
import requests
import zipfile
import pandas as pd
import io

DATA_DIR = 'data'
MOVIELENS_URL = 'https://files.grouplens.org/datasets/movielens/ml-100k.zip'
PROCESSED_FILE = os.path.join(DATA_DIR, 'processed_movies.csv')

def download_and_extract_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    
    # Check if raw files exist to avoid redownloading
    u_data_path = os.path.join(DATA_DIR, 'ml-100k', 'u.data')
    if os.path.exists(u_data_path):
        print("Dataset already exists.")
        return

    print(f"Downloading dataset from {MOVIELENS_URL}...")
    try:
        response = requests.get(MOVIELENS_URL, stream=True, timeout=30)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as z:
            z.extractall(DATA_DIR)
        print("Download and extraction complete.")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        raise

def load_and_preprocess_data():
    u_data_path = os.path.join(DATA_DIR, 'ml-100k', 'u.data')
    u_item_path = os.path.join(DATA_DIR, 'ml-100k', 'u.item')

    # Load ratings
    # u.data: user id | item id | rating | timestamp
    ratings_cols = ['user_id', 'movie_id', 'rating', 'timestamp']
    ratings = pd.read_csv(u_data_path, sep='\t', names=ratings_cols, encoding='latin-1')

    # Load movies
    # u.item: movie id | movie title | release date | video release date | IMDb URL | unknown | Action | ...
    # We only need movie_id, title, and genres (which need to be constructed from the one-hot columns)
    
    # Define genre columns based on dataset documentation
    genre_cols = [
        "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", 
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", 
        "Romance", "Sci-Fi", "Thriller", "War", "Western"
    ]
    item_cols = ['movie_id', 'title', 'release_date', 'video_release_date', 'IMDb_URL'] + genre_cols
    
    movies = pd.read_csv(u_item_path, sep='|', names=item_cols, encoding='latin-1')
    
    # Create a 'genres' column by combining the one-hot encoded columns
    def get_genres(row):
        return '|'.join([col for col in genre_cols if row[col] == 1])

    movies['genres'] = movies.apply(get_genres, axis=1)
    
    # Keep only relevant columns
    movies = movies[['movie_id', 'title', 'genres']]

    # Merge ratings and movies
    merged_df = pd.merge(ratings, movies, on='movie_id')
    
    # Select final columns
    final_df = merged_df[['user_id', 'movie_id', 'rating', 'title', 'genres']]
    
    # Save to CSV
    print(f"Saving processed data to {PROCESSED_FILE}...")
    final_df.to_csv(PROCESSED_FILE, index=False)
    print("Data preprocessing complete.")

if __name__ == "__main__":
    download_and_extract_data()
    load_and_preprocess_data()
