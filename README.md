
# Movie Recommendation System (Synthetic Sample)

This project contains a small MovieLens-like synthetic dataset and a simple item-based collaborative filtering model.

## Files
- data/movies.csv : movie metadata
- data/ratings.csv : user ratings
- scripts/train_model.py : script to train item-based model and save artifacts to app/model.pkl
- app/app.py : Streamlit app to get recommendations by movie title or user id
- notebooks/movie_recommender.ipynb : quick notebook to explore data
- requirements.txt : dependencies

## How to run
1. Install dependencies:
    pip install -r requirements.txt
2. Train the model (this creates `app/model.pkl`):
    python scripts/train_model.py
3. Run Streamlit app:
    streamlit run app/app.py

Note: This project uses synthetic data for offline learning and demo purposes.
