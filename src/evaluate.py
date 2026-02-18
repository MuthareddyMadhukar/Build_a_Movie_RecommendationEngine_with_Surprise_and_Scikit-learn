import pandas as pd
import numpy as np
import os
import json
from collections import defaultdict
from surprise import Reader, Dataset, SVD, KNNBasic, accuracy
from surprise.model_selection import train_test_split as surprise_train_test_split

DATA_DIR = 'data'
OUTPUT_DIR = 'output'
PROCESSED_FILE = os.path.join(DATA_DIR, 'processed_movies.csv')
METRICS_FILE = os.path.join(OUTPUT_DIR, 'evaluation_metrics.json')

def load_data():
    return pd.read_csv(PROCESSED_FILE)

def precision_recall_at_k(predictions, k=10, threshold=3.5):
    """Return precision and recall at k metrics for each user."""

    # First map the predictions to each user.
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))

    precisions = dict()
    recalls = dict()

    for uid, user_ratings in user_est_true.items():

        # Sort user ratings by estimated value
        user_ratings.sort(key=lambda x: x[0], reverse=True)

        # Number of relevant items
        n_rel = sum((true_r >= threshold) for (_, true_r) in user_ratings)

        # Number of recommended items in top k
        n_rec_k = sum((est >= threshold) for (est, _) in user_ratings[:k])

        # Number of relevant and recommended items in top k
        n_rel_and_rec_k = sum(((true_r >= threshold) and (est >= threshold))
                              for (est, true_r) in user_ratings[:k])

        # Precision@K: Proportion of recommended items that are relevant
        precisions[uid] = n_rel_and_rec_k / k if k != 0 else 0

        # Recall@K: Proportion of relevant items that are recommended
        recalls[uid] = n_rel_and_rec_k / n_rel if n_rel != 0 else 0

    return precisions, recalls

def ndcg_at_k(predictions, k=10):
    """Return NDCG at k for each user."""
    # DCG = rel_1 + sum(rel_i / log2(i+1))
    # IDCG = ideal DCG (sorted by true rating)
    
    user_est_true = defaultdict(list)
    for uid, _, true_r, est, _ in predictions:
        user_est_true[uid].append((est, true_r))
        
    ndcg = {}
    
    for uid, user_ratings in user_est_true.items():
        # Sort by estimated rating for our ranking
        user_ratings.sort(key=lambda x: x[0], reverse=True)
        top_k = user_ratings[:k]
        
        # Calculate DCG. True relevance is the true rating? 
        # Usually relevance is binary or graded. Let's use true rating as relevance.
        dcg = 0
        for i, (est, true_r) in enumerate(top_k):
            dcg += true_r / np.log2(i + 2)
            
        # Calculate IDCG. Sort by true rating.
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_k_ideal = user_ratings[:k]
        
        idcg = 0
        for i, (est, true_r) in enumerate(top_k_ideal):
            idcg += true_r / np.log2(i + 2)
            
        ndcg[uid] = dcg / idcg if idcg > 0 else 0
        
    return ndcg

def evaluate_models():
    print("Loading data for evaluation...")
    df = load_data()
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(df[['user_id', 'movie_id', 'rating']], reader)
    
    # Split into train and test
    trainset, testset = surprise_train_test_split(data, test_size=0.25, random_state=42)
    
    results = {}
    
    # 1. User-Based CF
    print("Evaluating User-Based CF...")
    sim_options = {'name': 'cosine', 'user_based': True}
    algo_user = KNNBasic(sim_options=sim_options)
    algo_user.fit(trainset)
    predictions_user = algo_user.test(testset)
    
    rmse_user = accuracy.rmse(predictions_user, verbose=False)
    precisions_user, _ = precision_recall_at_k(predictions_user, k=10, threshold=4.0)
    ndcg_user = ndcg_at_k(predictions_user, k=10)
    
    avg_precision_user = sum(prec for prec in precisions_user.values()) / len(precisions_user)
    avg_ndcg_user = sum(score for score in ndcg_user.values()) / len(ndcg_user)
    
    results['user_based_cf'] = {
        'rmse': rmse_user,
        'precision_at_10': avg_precision_user,
        'ndcg_at_10': avg_ndcg_user
    }
    
    # 2. SVD
    print("Evaluating SVD...")
    algo_svd = SVD(random_state=42)
    algo_svd.fit(trainset)
    predictions_svd = algo_svd.test(testset)
    
    rmse_svd = accuracy.rmse(predictions_svd, verbose=False)
    precisions_svd, _ = precision_recall_at_k(predictions_svd, k=10, threshold=4.0)
    ndcg_svd = ndcg_at_k(predictions_svd, k=10)
    
    avg_precision_svd = sum(prec for prec in precisions_svd.values()) / len(precisions_svd)
    avg_ndcg_svd = sum(score for score in ndcg_svd.values()) / len(ndcg_svd)
    
    results['svd'] = {
        'rmse': rmse_svd,
        'precision_at_10': avg_precision_svd,
        'ndcg_at_10': avg_ndcg_svd
    }
    
    # Save results
    print(f"Saving evaluation metrics to {METRICS_FILE}...")
    with open(METRICS_FILE, 'w') as f:
        json.dump(results, f, indent=4)
        
    print("Evaluation complete.")

if __name__ == "__main__":
    evaluate_models()
