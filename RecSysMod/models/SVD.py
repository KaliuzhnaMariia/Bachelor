import pandas as pd
import numpy as np
from math import sqrt
import random
from sklearn.metrics import precision_score, recall_score
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import mean_squared_error

data_path = 'ml-20m/ratings.csv'
data = pd.read_csv(data_path, nrows=100_000)

movies_data_path = 'ml-20m/movies.csv'
movies_data = pd.read_csv(movies_data_path)

def view_and_edit_user_history(user_id, ratings, movies, save_to_file=True):
    user_ratings = ratings[ratings['userId'] == user_id]
    user_movies = user_ratings[['movieId', 'rating']].merge(
        movies[['movieId', 'title']], on='movieId', how='left'
    )

    print(f"History of ratings for user {user_id}:\n")
    print(user_movies[['title', 'rating']])

    edit = input("Would you like to edit a rating? (y/n): ").strip().lower()
    if edit == 'y':
        movie_title = input("Enter the movie title you want to edit: ").strip().lower()
        movie_row = user_movies[user_movies['title'].str.lower().str.contains(movie_title)]

        if movie_row.empty:
            print(f"Error: Movie '{movie_title}' not found in your history.")
        else:
            print("Found the following movie(s):")
            print(movie_row[['title', 'rating']])

            movie_id = movie_row.iloc[0]['movieId']
            new_rating = float(input(f"Enter new rating for {movie_title}: ").strip())

            ratings.loc[
                (ratings['userId'] == user_id) & (ratings['movieId'] == movie_id),
                'rating'
            ] = new_rating

            updated_row = ratings[ 
                (ratings['userId'] == user_id) & (ratings['movieId'] == movie_id)
            ]
            print(f"Updated row for movie {movie_title}:")
            print(updated_row[['movieId', 'rating']])

    if save_to_file:
        try:
            ratings.to_csv('ml-20m/ratings.csv', index=False)
            print("Changes saved!")
        except Exception as e:
            print(f"Error while saving to file: {e}")
    else:
        print("⚠️ Changes NOT saved.")

    return ratings

user_id_input = int(input("Enter your user ID to view and edit your history: "))
ratings = view_and_edit_user_history(user_id_input, data, movies_data, save_to_file=False)

user_item_matrix = data.pivot(index='userId', columns='movieId', values='rating')

original_user_item_matrix = user_item_matrix.copy()

user_item_matrix = user_item_matrix.fillna(user_item_matrix.mean(axis=0))

def compute_mse(actual, predicted):
    return mean_squared_error(actual.values.flatten(), predicted.values.flatten())

mse_values = []

for i in range(1, 6):
    svd = TruncatedSVD(n_components=i)
    decomposed_matrix = svd.fit_transform(user_item_matrix)
    approximate_matrix = np.dot(decomposed_matrix, svd.components_)

    mse = compute_mse(user_item_matrix, pd.DataFrame(approximate_matrix, index=user_item_matrix.index, columns=user_item_matrix.columns))
    mse_values.append(mse)

plt.plot(range(1, 6), mse_values, marker='o')
plt.xlabel('Number of components')
plt.ylabel('MSE')
plt.title('MSE vs. Number of components')
plt.grid(True)
plt.show()

best_n_components = np.argmin(mse_values) + 1
print(f"Best number of components (based on MSE): {best_n_components}")

svd = TruncatedSVD(n_components=best_n_components)
decomposed_matrix = svd.fit_transform(user_item_matrix)
approximate_matrix = np.dot(decomposed_matrix, svd.components_)

predicted_ratings = pd.DataFrame(approximate_matrix, index=user_item_matrix.index, columns=user_item_matrix.columns)

actual_ratings = user_item_matrix.values.flatten()
predicted_ratings_flat = approximate_matrix.flatten()

rmse = sqrt(mean_squared_error(actual_ratings, predicted_ratings_flat))
print(f"RMSE: {rmse:.4f}")

threshold = 3.0  
actual_binary = (actual_ratings >= threshold).astype(int)
predicted_binary = (predicted_ratings_flat >= threshold).astype(int)

random_user_id = random.choice(user_item_matrix.index)
random_movie_id = random.choice(user_item_matrix.columns)

predicted_rating = predicted_ratings.loc[random_user_id, random_movie_id]
actual_rating = user_item_matrix.loc[random_user_id, random_movie_id]

precision = precision_score(actual_binary, predicted_binary)
recall = recall_score(actual_binary, predicted_binary)

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")

print(f'Dry run prediction for user-id:{random_user_id} and movie-id:{random_movie_id} is: {predicted_rating:.4f}, actual rating is: {actual_rating}')

def get_recommendations(user_id_input, predicted_ratings, original_user_item_matrix, movies_data, top_n=10):
    rated_movies = original_user_item_matrix.loc[user_id_input].dropna().index.tolist()

    user_predictions = predicted_ratings.loc[user_id_input]

    top_recommendations = user_predictions.sort_values(ascending=False)
    
    top_recommendations = top_recommendations[~top_recommendations.index.isin(rated_movies)]

    top_n_recommendations = top_recommendations.head(top_n)
    
    if top_n_recommendations.empty:
        print("No new recommendations available.")
    else:
        print(f"\nTop recommendations for user {user_id_input} (excluding already rated movies):")
        
        for movie_id in top_n_recommendations.index:
            movie_info = movies_data[movies_data['movieId'] == movie_id].iloc[0]
            print(f"Movie: {movie_info['title']}, Genre: {movie_info['genres']}")

user_id_input = int(input("Enter your user ID to get recommendations: "))
get_recommendations(user_id_input, predicted_ratings, original_user_item_matrix, movies_data, top_n=10)

