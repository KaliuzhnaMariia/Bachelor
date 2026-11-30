import streamlit as st
import json
import pandas as pd
import numpy as np
import time
import os
import torch
import torch.nn as nn
from torch.nn import Module
from PIL import Image
import joblib

st.set_page_config(page_title="Recommender System", layout="wide")

st.markdown("""
<style>
/* Налаштування шрифтів та згладжування тексту */
.stApp {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
    color: #1e2d24;
}

/* Красиві закруглення для всіх типів полів введення */
div[data-baseweb="input"], div[data-baseweb="select"] {
    border-radius: 10px !important;
}

/* Оформлення карток метрик з елегантним зеленим акцентом зліва */
[data-testid="stMetric"] {
    background-color: #ffffff !important;
    border: 1px solid #e0e6e2 !important;
    border-left: 5px solid #385a47 !important;
    padding: 20px !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 6px rgba(56, 90, 71, 0.03) !important;
}

/* Додаткові закруглення для таблиць та блоків з даними */
[data-testid="stDataFrame"], table {
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* Плавний перехід при наведенні на кнопки */
.stButton > button {
    border-radius: 10px !important;
    padding: 0.5rem 2rem !important;
    transition: all 0.2s ease-in-out !important;
}

/* Зменшення відступів зверху сторінки для більшої компактності */
.block-container {
    padding-top: 2rem !important;
    padding-bottom: 2rem !important;
}
</style>
""", unsafe_allow_html=True)

class NeuralColabFilteringNet(nn.Module):
    def __init__(self, user_count, movie_count, embedding_size=64,
                 hidden_layers=(128, 64, 32, 16, 8), dropout_rate=None, output_range=(1, 5)):
        super().__init__()
        self.user_hash_size = user_count
        self.movie_hash_size = movie_count
        self.user_embedding = nn.Embedding(user_count, embedding_size)
        self.movie_embedding = nn.Embedding(movie_count, embedding_size)
        
        seq = []
        input_units = hidden_layers[0]
        for num_units in hidden_layers[1:]:
            seq.append(nn.Linear(input_units, num_units))
            seq.append(nn.ReLU())
            if dropout_rate: seq.append(nn.Dropout(dropout_rate))
            input_units = num_units
            
        seq.append(nn.Linear(hidden_layers[-1], 1))
        seq.append(nn.Sigmoid())
        self.MLP = nn.Sequential(*seq)
        
        self.norm_min = min(output_range)
        self.norm_range = abs(output_range[0] - output_range[1]) + 1

    def forward(self, user_id, movie_id):
        user_features = self.user_embedding(user_id % self.user_hash_size)
        movie_features = self.movie_embedding(movie_id % self.movie_hash_size)
        x = torch.cat([user_features, movie_features], dim=1)
        x = self.MLP(x)
        return x * self.norm_range + self.norm_min

class WideAndDeepNet(nn.Module):
    def __init__(self, user_count, movie_count, num_genres, embedding_size=64,
                 hidden_layers=(128, 64, 32, 16, 8), dropout_rate=0.2, output_range=(1, 5)):
        super().__init__()
        self.user_hash_size = user_count
        self.movie_hash_size = movie_count
        self.user_embedding = nn.Embedding(user_count, embedding_size)
        self.movie_embedding = nn.Embedding(movie_count, embedding_size)
        
        seq = []
        curr_dim = embedding_size * 2
        for h in hidden_layers:
            seq.append(nn.Linear(curr_dim, h))
            seq.append(nn.ReLU())
            if dropout_rate: seq.append(nn.Dropout(dropout_rate))
            curr_dim = h
        seq.append(nn.Linear(curr_dim, 1))
        self.deep_mlp = nn.Sequential(*seq)
        
        self.wide_linear = nn.Linear(num_genres, 1)
        self.final_sigmoid = nn.Sigmoid()
        self.norm_min = min(output_range)
        self.norm_range = abs(output_range[0] - output_range[1]) + 1

    def forward(self, ids, wide_features):
        user_emb = self.user_embedding(ids[:, 0] % self.user_hash_size)
        movie_emb = self.movie_embedding(ids[:, 1] % self.movie_hash_size)
        deep_in = torch.cat([user_emb, movie_emb], dim=1)
        deep_out = self.deep_mlp(deep_in)
        wide_out = self.wide_linear(wide_features)
        combined = deep_out + wide_out
        out = self.final_sigmoid(combined)
        return out * self.norm_range + self.norm_min

SIZE_MAP = {
    "250k": 250_000, "500k": 500_000, "1M": 1_000_000, "2M": 2_000_000, "2,5M": 2_500_000, "5M": 5_000_000, "10M": 10_000_000, "15M": 15_000_000, "20M": 20_000_000,
}

@st.cache_data
def load_dataset(size_int):
    ratings = pd.read_csv('data/ml-20m/ratings.csv', nrows=size_int)
    movies = pd.read_csv('data/ml-20m/movies.csv')
    
    genres_df = movies['genres'].str.get_dummies(sep='|')
    movies_with_genres = pd.concat([movies, genres_df], axis=1)
    genre_columns = list(genres_df.columns)
    
    return ratings, movies_with_genres, genre_columns

@st.cache_resource
def load_trained_model(model_name, size_int, user_count, movie_count, num_genres):
    device = torch.device('cpu') 
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    if model_name == "NCF":
        model = NeuralColabFilteringNet(user_count, movie_count)
        path = os.path.join(base_dir, "checkpoints", f"ncf_{size_int}.pth")
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            return model
            
    elif model_name == "Wide & Deep":
        model = WideAndDeepNet(user_count, movie_count, num_genres)
        path = os.path.join(base_dir, "checkpoints", f"wide_deep_{size_int}.pth")
        if os.path.exists(path):
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            model.eval()
            return model
            
    elif model_name == "SVD":
        path = os.path.join(base_dir, "checkpoints", f"svd_{size_int}.joblib")
        if os.path.exists(path):
            return joblib.load(path)
            
    return None

st.sidebar.title("System Settings")

selected_model = st.sidebar.selectbox(
    "Select model architecture:",
    ["NCF", "Wide & Deep", "SVD"]
)

selected_size_label = st.sidebar.selectbox(
    "Training data volume (Checkpoints):",
    list(SIZE_MAP.keys())
)

st.sidebar.markdown("---")
st.sidebar.info("This panel controls which saved weights are loaded into memory for real-time inference.")

size_int = SIZE_MAP[selected_size_label]
ratings, movies, genre_cols = load_dataset(size_int)

user_count = ratings["userId"].max() + 1
movie_count = ratings["movieId"].max() + 1

model = load_trained_model(selected_model, size_int, user_count, movie_count, len(genre_cols))

st.title("Deep Learning in Recommender Systems")
st.markdown(f"**Current Configuration:** Model `{selected_model}` | Data Size `{selected_size_label}`")

if model is None:
    st.error(f"Weights for {selected_model} on {selected_size_label} data not found! Please train the model first.")
    st.stop()

tab_analytics, tab_inference = st.tabs(["Analytics & Metrics", "Generate Recommendations"])

with tab_analytics:
    st.header("Model Evaluation & Training History")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    metrics_file = ""
    if selected_model == "NCF":
        metrics_file = os.path.join(base_dir, "checkpoints", f"metrics_ncf_{size_int}.json")
    elif selected_model == "Wide & Deep":
        metrics_file = os.path.join(base_dir, "checkpoints", f"metrics_wide_deep_{size_int}.json")
    elif selected_model == "SVD":
        metrics_file = os.path.join(base_dir, "checkpoints", f"metrics_svd_{size_int}.json")
        
    if os.path.exists(metrics_file):
        with open(metrics_file, "r") as f:
            current_metrics = json.load(f)
    else:
        current_metrics = {"RMSE": "N/A", "Precision": "N/A", "Recall": "N/A"}
        
    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE (Root Mean Squared Error)", current_metrics["RMSE"])
    col2.metric("Precision", current_metrics["Precision"])
    col3.metric("Recall", current_metrics["Recall"])
    
    st.markdown("---")
    
    plot_path = ""
    if selected_model == "NCF":
        plot_path = os.path.join(base_dir, "plots", f"loss_curve_ncf_{size_int}.png")
    elif selected_model == "Wide & Deep":
        plot_path = os.path.join(base_dir, "plots", f"loss_curve_wide_deep_{size_int}.png")
    elif selected_model == "SVD":
        plot_path = os.path.join(base_dir, "plots", f"svd_mse_{size_int}.png")
        
    if os.path.exists(plot_path):
        img = Image.open(plot_path)
        st.image(img, caption=f"Training Metrics for {selected_model} ({selected_size_label})", use_container_width=True)
    else:
        st.warning("Training plot not found in the 'plots' folder for this configuration.")

with tab_inference:
    st.header("Personalized Recommendations")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        user_id = st.number_input("Enter User ID:", min_value=1, max_value=user_count-1, value=1, step=1)
        top_k = st.slider("Recommendations count:", 5, 20, 10)
    
    if st.button("Generate Recommendations", type="primary"):
        with st.spinner('Analyzing user history and generating predictions...'):
            
            user_history = ratings[ratings['userId'] == user_id].merge(movies[['movieId', 'title', 'genres']], on='movieId')
            st.subheader(f"Viewing history for User {user_id} ({len(user_history)} rated movies):")
            st.dataframe(user_history[['title', 'genres', 'rating']].sort_values(by='rating', ascending=False).head(10), use_container_width=True)
            
            rated_movie_ids = user_history['movieId'].tolist()
            unrated_movies = movies[~movies['movieId'].isin(rated_movie_ids)].copy()
            
            if unrated_movies.empty:
                st.info("This user has rated all available movies!")
                st.stop()

            if selected_model == "NCF" or selected_model == "Wide & Deep":
                user_tensor = torch.LongTensor([user_id] * len(unrated_movies))
                movie_tensor = torch.LongTensor(unrated_movies['movieId'].values)
                
                with torch.no_grad():
                    if selected_model == "NCF":
                        preds = model(user_tensor, movie_tensor).numpy().flatten()
                    else: 
                        ids_tensor = torch.stack([user_tensor, movie_tensor], dim=1)
                        wide_tensor = torch.FloatTensor(unrated_movies[genre_cols].values)
                        preds = model(ids_tensor, wide_tensor).numpy().flatten()
                
                unrated_movies['Predicted Rating'] = preds
                
            elif selected_model == "SVD":
                user_factors = model["user_factors"]
                item_factors = model["item_factors"]
                user_id_to_idx = model["user_id_to_idx"]
                movie_id_to_idx = model["movie_id_to_idx"]
                
                global_mean = model.get("global_mean", float(ratings["rating"].mean()))
                user_bias = model.get("user_bias", {})
                movie_bias = model.get("movie_bias", {})
                
                base_user_pred = global_mean + user_bias.get(user_id, 0)
                
                if user_id not in user_id_to_idx:
                    preds = np.array([float(np.clip(base_user_pred + movie_bias.get(m_id, 0), 1.0, 5.0)) for m_id in unrated_movies['movieId'].values])
                else:
                    u_idx = user_id_to_idx[user_id]
                    preds = []
                    
                    for m_id in unrated_movies['movieId'].values:
                        base_pred = base_user_pred + movie_bias.get(m_id, 0)
                        
                        if m_id in movie_id_to_idx:
                            i_idx = movie_id_to_idx[m_id]
                            raw_score = base_pred + np.dot(user_factors[u_idx], item_factors[i_idx])
                            score = float(np.clip(raw_score, 1.0, 5.0))
                            preds.append(score)
                        else:
                            preds.append(float(np.clip(base_pred, 1.0, 5.0)))
                            
                    preds = np.array(preds)
                
                unrated_movies['Predicted Rating'] = preds
            recs = unrated_movies.sort_values(by='Predicted Rating', ascending=False).head(top_k)
            st.subheader(f"Top {top_k} Recommended Movies:")
            st.table(recs[['title', 'genres', 'Predicted Rating']].reset_index(drop=True).style.format({'Predicted Rating': "{:.2f}"}))

    st.markdown("---")
    st.subheader("Check Prediction for a Specific Movie")
    
    search_query = st.text_input("Enter movie title to search:", "")
    
    if search_query:
        matched_movies = movies[movies['title'].str.contains(search_query, case=False, na=False)]
        
        if not matched_movies.empty:
            movie_options = matched_movies.set_index('movieId')['title'].to_dict()
            selected_movie_id = st.selectbox("Select the exact movie from the search results:", 
                                             options=list(movie_options.keys()), 
                                             format_func=lambda x: movie_options[x])
            
            existing_rating = ratings[(ratings['userId'] == user_id) & (ratings['movieId'] == selected_movie_id)]
            
            if not existing_rating.empty:
                real_rating = existing_rating['rating'].values[0]
                st.info(f"User {user_id} has already rated this movie in the original dataset: **{real_rating}** stars.")
            else:
                st.warning(f"No historical rating found for User {user_id} regarding this movie. The model will generate a prediction.")
            
            predicted_score = 0.0
            movie_data = movies[movies['movieId'] == selected_movie_id]
            
            if movie_data.empty:
                st.error("Selected movie metadata missing from the current data slice configuration.")
            else:
                if selected_model == "NCF":
                    u_t = torch.LongTensor([user_id])
                    m_t = torch.LongTensor([selected_movie_id])
                    with torch.no_grad():
                        predicted_score = model(u_t, m_t).item()
                        
                elif selected_model == "Wide & Deep":
                    u_t = torch.LongTensor([user_id])
                    m_t = torch.LongTensor([selected_movie_id])
                    ids_tensor = torch.stack([u_t, m_t], dim=1)
                    
                    wide_features = movie_data[genre_cols].values
                    wide_tensor = torch.FloatTensor(wide_features)
                    
                    with torch.no_grad():
                        predicted_score = model(ids_tensor, wide_tensor).item()
                        
                elif selected_model == "SVD":
                    user_factors = model["user_factors"]
                    item_factors = model["item_factors"]
                    user_id_to_idx = model["user_id_to_idx"]
                    movie_id_to_idx = model["movie_id_to_idx"]
                    
                    global_mean = model.get("global_mean", float(ratings["rating"].mean()))
                    user_bias = model.get("user_bias", {})
                    movie_bias = model.get("movie_bias", {})
                    
                    base_pred = global_mean + user_bias.get(user_id, 0) + movie_bias.get(selected_movie_id, 0)
                    
                    if user_id not in user_id_to_idx or selected_movie_id not in movie_id_to_idx:
                        predicted_score = float(np.clip(base_pred, 1.0, 5.0))
                    else:
                        u_idx = user_id_to_idx[user_id]
                        i_idx = movie_id_to_idx[selected_movie_id]
                        
                        raw_score = base_pred + np.dot(user_factors[u_idx], item_factors[i_idx])
                        predicted_score = float(np.clip(raw_score, 1.0, 5.0))
                
                st.success(f"Predicted rating by `{selected_model}` for User {user_id}: **{predicted_score:.2f}** stars.")
                
                st.markdown("Simulate Preference Adjustment:")
                default_slider_val = float(real_rating if not existing_rating.empty else round(predicted_score, 1))
                default_slider_val = max(1.0, min(5.0, default_slider_val))
                
                new_rating = st.slider("Provide a new rating for this user (simulating a change of preference):", 1.0, 5.0, default_slider_val, 0.5)
                if st.button("Save New Rating in Session"):
                    if not existing_rating.empty:
                        ratings.loc[(ratings['userId'] == user_id) & (ratings['movieId'] == selected_movie_id), 'rating'] = new_rating
                    else:
                        new_row = pd.DataFrame([{'userId': user_id, 'movieId': selected_movie_id, 'rating': new_rating}])
                        ratings = pd.concat([ratings, new_row], ignore_index=True)
                    
                    st.success(f"Rating successfully updated to {new_rating}.")
        else:
            st.error("No movies found matching the query. Please try a different title.")