import os
import json
from pathlib import Path
from math import sqrt
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error, precision_score, recall_score

os.makedirs("checkpoints", exist_ok=True)
os.makedirs("plots", exist_ok=True)


def load_data(n_rows):
    data_path = Path(__file__).parent.parent / "data" / "ml-20m"
    ratings = pd.read_csv(data_path / "ratings.csv", nrows=n_rows)
    movies = pd.read_csv(data_path / "movies.csv", encoding="latin-1")
    return ratings, movies

TARGET_SIZES = [250_000, 500_000, 1_000_000, 2_000_000, 2_500_000, 5_000_000]


for size in TARGET_SIZES:
    print(f"\nSVD WITH BIASES TRAINING | DATA SIZE: {size:,}")

    ratings, movies = load_data(size)

    train_data, test_data = train_test_split(
        ratings,
        test_size=0.2,
        random_state=42
    )

    print("Building user-item matrix and calculating biases")
    user_item = train_data.pivot(
        index="userId",
        columns="movieId",
        values="rating"
    )

    user_ids = user_item.index.to_list()
    movie_ids = user_item.columns.to_list()

    user_id_to_idx = {u: i for i, u in enumerate(user_ids)}
    movie_id_to_idx = {m: i for i, m in enumerate(movie_ids)}

    global_mean = float(train_data["rating"].mean())
    user_bias = (train_data.groupby("userId")["rating"].mean() - global_mean).to_dict()
    movie_bias = (train_data.groupby("movieId")["rating"].mean() - global_mean).to_dict()

    matrix = np.zeros(user_item.shape)
    for u_id in user_ids:
        for m_id in movie_ids:
            val = user_item.at[u_id, m_id]
            if not pd.isna(val):
                u_idx = user_id_to_idx[u_id]
                m_idx = movie_id_to_idx[m_id]
                matrix[u_idx, m_idx] = val - global_mean - user_bias.get(u_id, 0) - movie_bias.get(m_id, 0)

    print("Executing Truncated SVD matrix factorization")
    svd = TruncatedSVD(n_components=100, random_state=42)
    user_factors = svd.fit_transform(matrix)         
    item_factors = svd.components_.T                 

    print("Evaluating model performance on unseen test data")
    preds, actual = [], []

    for row in test_data.itertuples():
        base_pred = global_mean + user_bias.get(row.userId, 0) + movie_bias.get(row.movieId, 0)
        
        if row.userId in user_id_to_idx and row.movieId in movie_id_to_idx:
            u = user_id_to_idx[row.userId]
            i = movie_id_to_idx[row.movieId]
            interaction = np.dot(user_factors[u], item_factors[i])
            pred = base_pred + interaction
        else:
            pred = base_pred

        pred = float(np.clip(pred, 1.0, 5.0))

        preds.append(pred)
        actual.append(row.rating)

    preds = np.array(preds)
    actual = np.array(actual)

    rmse = sqrt(mean_squared_error(actual, preds))
    
    actual_bin = (actual >= 3.0).astype(int)
    pred_bin = (preds >= 3.0).astype(int)
    
    precision = precision_score(actual_bin, pred_bin, zero_division=0)
    recall = recall_score(actual_bin, pred_bin, zero_division=0)

    print(f"RMSE      : {rmse:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")

    bundle = {
        "svd": svd,
        "user_factors": user_factors,
        "item_factors": item_factors,
        "user_id_to_idx": user_id_to_idx,
        "movie_id_to_idx": movie_id_to_idx,
        "global_mean": global_mean,
        "user_bias": user_bias,
        "movie_bias": movie_bias
    }

    joblib.dump(bundle, f"checkpoints/svd_{size}.joblib")

    with open(f"checkpoints/metrics_svd_{size}.json", "w") as f:
        json.dump({
            "RMSE": round(rmse, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4)
        }, f)
        
    print(f"Model and metrics successfully saved for size {size}.\n")

print("TRAINING PROCESS COMPLETELY DONE!")