
# train_model.py
# Trains a simple item-based collaborative filtering model (cosine similarity) and saves artifacts.
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# Load data
movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")

# Create user-item pivot (movies as columns)
pivot = ratings.pivot_table(index="userId", columns="movieId", values="rating").fillna(0)
# Compute item-item cosine similarity
item_sim = cosine_similarity(pivot.T)
# Save model artifacts
artifacts = {
    "movies": movies,
    "pivot": pivot,            # can be large for real datasets
    "item_similarity": item_sim
}
joblib.dump(artifacts, "app/model.pkl")
print("Model trained and saved to app/model.pkl")
