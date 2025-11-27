
import streamlit as st
import pandas as pd, numpy as np, joblib

st.set_page_config(page_title="Movie Recommendation System", layout="centered")
st.title("Movie Recommendation System")

try:
    artifacts = joblib.load("app/model.pkl")
    movies = artifacts["movies"]
    pivot = artifacts["pivot"]
    item_sim = artifacts["item_similarity"]
except Exception as e:
    st.warning("Model artifacts not found. Run the training script first: scripts/train_model.py")
    st.stop()

movie_titles = movies["title"].tolist()

st.sidebar.header("Get Recommendations")
choice = st.sidebar.radio("Choose mode", ["By movie title", "By user id"])

def recommend_by_movie(title, topk=10):
    # find movieId
    row = movies[movies["title"].str.lower() == title.lower()]
    if row.empty:
        return []
    movieId = int(row["movieId"].iloc[0])
    # index in matrix (movieId corresponds to column movieId in pivot)
    if movieId not in pivot.columns:
        return []
    idx = list(pivot.columns).index(movieId)
    sims = item_sim[idx]
    # argsort descending excluding itself
    top_idx = np.argsort(sims)[::-1]
    recs = []
    for i in top_idx:
        if i == idx: 
            continue
        rec_movieId = pivot.columns[i]
        rec_title = movies[movies["movieId"] == rec_movieId]["title"].values[0]
        recs.append((rec_title, float(sims[i])))
        if len(recs) >= topk:
            break
    return recs

def recommend_for_user(user_id, topk=10):
    if user_id not in pivot.index:
        return []
    user_ratings = pivot.loc[user_id]
    # find movies user rated > 0
    rated = user_ratings[user_ratings > 0]
    # score candidate movies by weighted sum of similarities
    scores = np.zeros(item_sim.shape[0])
    for movieId, r in rated.items():
        idx = list(pivot.columns).index(movieId)
        scores += item_sim[idx] * r
    # remove movies already rated
    for movieId in rated.index:
        idx = list(pivot.columns).index(movieId)
        scores[idx] = -np.inf
    top_idx = np.argsort(scores)[::-1]
    recs = []
    for i in top_idx:
        rec_movieId = pivot.columns[i]
        rec_title = movies[movies["movieId"] == rec_movieId]["title"].values[0]
        recs.append((rec_title, float(scores[i])))
        if len(recs) >= topk:
            break
    return recs

if choice == "By movie title":
    title = st.selectbox("Select a movie", options=movie_titles)
    if st.button("Recommend similar movies"):
        recs = recommend_by_movie(title, topk=10)
        if not recs:
            st.write("No recommendations found.")
        else:
            for t, s in recs:
                st.write(f"- {t} (score: {s:.3f})")

else:
    userId = st.number_input("Enter user id", min_value=1, max_value=100000, value=1)
    if st.button("Recommend for user"):
        recs = recommend_for_user(userId, topk=10)
        if not recs:
            st.write("No recommendations found for this user id.")
        else:
            for t, s in recs:
                st.write(f"- {t} (score: {s:.3f})")
