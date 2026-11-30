import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from math import sqrt
import random
from sklearn.metrics import precision_score, recall_score, mean_squared_error
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
import joblib  # Used for saving the sklearn models

# Create folders for saving results
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# 1. Data loading
def load_data(max_rows=2_000_000):
    data_path = Path(__file__).parent / 'ml-20m'
    print(f"Loading up to {max_rows:,} records into memory...")
    # Load only up to 2M records initially to save RAM
    ratings = pd.read_csv(data_path / 'ratings.csv', nrows=max_rows)
    movies = pd.read_csv(data_path / 'movies.csv')
    return ratings, movies

def compute_mse(actual, predicted):
    return mean_squared_error(actual.values.flatten(), predicted.values.flatten())

device_info = "CPU (TruncatedSVD runs on CPU by default)"
print(f'Device configured: {device_info}')

ratings_full, movies_data = load_data(max_rows=2_000_000)

# Target dataset sizes (up to 2M as requested)
target_sizes = [250_000, 500_000, 1_000_000, 2_000_000]

for size in target_sizes:
    print(f"\n{'='*50}")
    print(f"PREPARING AND TRAINING SVD FOR DATASET SIZE: {size:,} RECORDS")
    print(f"{'='*50}")

    # Slice the required number of rows
    ratings = ratings_full.head(size)
    
    print(f'Total dataset sample size: {len(ratings):,} positive samples (100%)')
    print(f'Unique Users in subset: {ratings["userId"].nunique():,}')
    print(f'Unique Movies in subset: {ratings["movieId"].nunique():,}')

    print("\nPivoting user-item matrix... (This might take a moment)")
    start_time = time.perf_counter()
    user_item_matrix = ratings.pivot(index='userId', columns='movieId', values='rating')
    
    print("Filling missing values with column means...")
    user_item_matrix = user_item_matrix.fillna(user_item_matrix.mean(axis=0))
    # Fill remaining NaNs with 0 (if a movie has absolutely no ratings in the subset)
    user_item_matrix = user_item_matrix.fillna(0) 

    mse_values = []
    components_range = range(1, 6)

    print("Evaluating different number of components...")
    for i in components_range:
        svd = TruncatedSVD(n_components=i, random_state=42)
        decomposed_matrix = svd.fit_transform(user_item_matrix)
        approximate_matrix = np.dot(decomposed_matrix, svd.components_)

        predicted_df = pd.DataFrame(approximate_matrix, index=user_item_matrix.index, columns=user_item_matrix.columns)
        mse = compute_mse(user_item_matrix, predicted_df)
        mse_values.append(mse)
        print(f"Components: {i} | MSE: {mse:.4f}")

    # Save MSE plot
    plt.figure(figsize=(8, 5))
    plt.plot(components_range, mse_values, marker='o', color='blue')
    plt.xlabel('Number of components')
    plt.ylabel('MSE')
    plt.title(f'MSE vs. Number of components (Data Size: {size:,})')
    plt.grid(True)
    
    plot_filename = f"plots/svd_mse_{size}.png"
    plt.savefig(plot_filename)
    plt.close()
    print(f"PLOT SAVED: {plot_filename}")

    best_n_components = np.argmin(mse_values) + 1
    print(f"\nBest number of components (based on MSE): {best_n_components}")

    print("Training final SVD model with best components...")
    final_svd = TruncatedSVD(n_components=best_n_components, random_state=42)
    decomposed_matrix = final_svd.fit_transform(user_item_matrix)
    approximate_matrix = np.dot(decomposed_matrix, final_svd.components_)

    predicted_ratings = pd.DataFrame(approximate_matrix, index=user_item_matrix.index, columns=user_item_matrix.columns)

    actual_ratings = user_item_matrix.values.flatten()
    predicted_ratings_flat = approximate_matrix.flatten()

    print("\nCalculating final metrics...")
    rmse = sqrt(mean_squared_error(actual_ratings, predicted_ratings_flat))
    
    threshold = 3.0  
    actual_binary = (actual_ratings >= threshold).astype(int)
    predicted_binary = (predicted_ratings_flat >= threshold).astype(int)

    precision = precision_score(actual_binary, predicted_binary, zero_division=0)
    recall = recall_score(actual_binary, predicted_binary, zero_division=0)

    print(f'Final RMSE: {rmse:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')

    # Dry run for a random user/movie
    random_user_id = random.choice(user_item_matrix.index)
    random_movie_id = random.choice(user_item_matrix.columns)
    predicted_val = predicted_ratings.loc[random_user_id, random_movie_id]
    actual_val = user_item_matrix.loc[random_user_id, random_movie_id]
    print(f'Dry run prediction for user-id:{random_user_id} and movie-id:{random_movie_id} is: {predicted_val:.4f}, actual rating is: {actual_val:.4f}')

    # Save checkpoint
    checkpoint_filename = f"checkpoints/svd_{size}.joblib"
    joblib.dump(final_svd, checkpoint_filename)
    print(f"MODEL SAVED: {checkpoint_filename}")
    print(f'Training completion duration: {(time.perf_counter() - start_time):.2f} sec.')

    # Free up memory before next loop iteration to prevent RAM crash
    del user_item_matrix, decomposed_matrix, approximate_matrix, predicted_ratings, actual_ratings, predicted_ratings_flat

print("\nAll SVD models have been successfully trained and saved!")