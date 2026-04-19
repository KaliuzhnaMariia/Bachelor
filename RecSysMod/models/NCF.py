from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score
import pandas as pd
import torch
from torch import nn
from torch import optim
import math
import os
import matplotlib.pyplot as plt
import time
from random  import randrange
import copy

# Data unpacking
def load_data(max_rows=None):
    data_path = Path(__file__).parent / 'ml-20m'
    ratings = pd.read_csv(data_path / 'ratings.csv')
    movies = pd.read_csv(data_path / 'movies.csv')

    if max_rows is not None:
        ratings = ratings.head(max_rows)

    return ratings, movies

ratings, movies = load_data(max_rows = 2_500_000)

user_count = ratings["userId"].nunique()
movie_count = movies["movieId"].nunique()

X = ratings[['userId','movieId']]
Y = ratings['rating'].astype(np.float32)

random_state = 7
test_size = 0.2

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = test_size, random_state = random_state)
datasets = {'train': (X_train, Y_train), 'test': (X_test, Y_test)}

print(f'Training dataset sample size: {len(X_train):,} positive samples ({len(X_train)/len(X)*100:.0f}%)')
print(f'Test dataset sample size: {len(X_test):,} positive samples ({len(X_test)/len(X)*100:.0f}%)')
print(f'Total dataset sample size: {len(X):,} positive samples (100%)')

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

    # Save the updated file only if explicitly allowed
    if save_to_file:
        ratings_path = str(Path(__file__).parent / 'ml-20m' / 'ratings.csv')
        try:
            ratings.to_csv(ratings_path, index=False)
            print("Changes saved!")
        except Exception as e:
            print(f"Error while saving to file: {e}")
    else:
        print("⚠️ Changes NOT saved to file (save_to_file=False).")

    return ratings

user_id_input = int(input("Enter your user ID to view and edit your history: "))
ratings = view_and_edit_user_history(user_id_input, ratings, movies, save_to_file=False)

class NeuralColabFilteringNet(nn.Module):
    def __init__(self, 
                 user_count,
                 movie_count,
                 embedding_size=64,
                 hidden_layers=(128, 64, 32, 16, 8),
                 dropout_rate=None,
                 output_range=(1, 5)):
      super().__init__()
      
      self.user_hash_size = user_count
      self.movie_hash_size = movie_count

      self.user_embedding = nn.Embedding(user_count, embedding_size)
      self.movie_embedding = nn.Embedding(movie_count, embedding_size)
      self.MLP = self._gen_MLP(embedding_size, hidden_layers, dropout_rate)
      if (dropout_rate):
        self.dropout = nn.Dropout(dropout_rate)
      
      assert output_range and len(output_range) == 2, "output_range has to be a tuple with two integers"
      self.norm_min = min(output_range)
      self.norm_range = abs(output_range[0] - output_range[1]) + 1

      self._init_params()
    
    def _gen_MLP(self, embedding_size, hidden_layers_units, dropout_rate):
      "Generates the MLP portion of the model architecture"

      assert (embedding_size * 2) == hidden_layers_units[0], "First input layer number of units has to be equal to twice the embedding size!"
      
      hidden_layers = []
      input_units = hidden_layers_units[0]

      for num_units in hidden_layers_units[1:]:
        hidden_layers.append(nn.Linear(input_units, num_units))
        hidden_layers.append(nn.ReLU())
        if (dropout_rate):
          hidden_layers.append(nn.Dropout(dropout_rate))
        input_units = num_units
      
      hidden_layers.append(nn.Linear(hidden_layers_units[-1], 1))
      hidden_layers.append(nn.Sigmoid())
      return nn.Sequential(*hidden_layers)
    
    def _init_params(self):
      "Initializes model parameters"
      def weights_init(m):
          if type(m) == nn.Linear:
              torch.nn.init.xavier_uniform_(m.weight)
              m.bias.data.fill_(0.01)
              
      self.user_embedding.weight.data.uniform_(-0.05, 0.05)
      self.movie_embedding.weight.data.uniform_(-0.05, 0.05)
      self.MLP.apply(weights_init)

    def forward(self, user_id, movie_id):
      "Computes forward pass"
      user_features = self.user_embedding(user_id % self.user_hash_size)
      movie_features = self.movie_embedding(movie_id % self.movie_hash_size)
      x = torch.cat([user_features, movie_features], dim=1)
      if hasattr(self, 'dropout'):
        x = self.dropout(x)
      x = self.MLP(x)
      normalized_output = x * self.norm_range + self.norm_min
      return normalized_output
  
ncf = NeuralColabFilteringNet(user_count, movie_count)
print(f"Our model architecture:\n\n{ncf}\n")

num_params = sum(p.numel() for p in ncf.parameters())
print(f'Number of model parameters: {num_params:,}, model training size: {num_params*4/(1024**2):.2f} MB')
ncf.eval()

class DatasetBatchIterator:
  "Iterates over labaled dataset in batches"
  def __init__(self, X, Y, batch_size, shuffle=True):
    self.X = np.asarray(X)
    self.Y = np.asarray(Y)
    
    if shuffle:
      index = np.random.permutation(X.shape[0])
      X = self.X[index]
      Y = self.Y[index]

    self.batch_size = batch_size
    self.n_batches = int(math.ceil(X.shape[0] / batch_size))
    self._current = 0 
        
  def __iter__(self):
    return self
    
  def __next__(self):
    return self.next()
    
  def next(self):
    if self._current >= self.n_batches:
      raise StopIteration()
    k = self._current
    self._current += 1
    bs = self.batch_size
    X_batch = torch.LongTensor(self.X[k*bs:(k + 1)*bs])
    Y_batch = torch.FloatTensor(self.Y[k*bs:(k + 1)*bs])

    return X_batch, Y_batch.view(-1, 1)

ncf._init_params()
ncf.train()

# Hyper parameters
lr = 1e-3
wd = 1e-4
batch_size = 2046
max_epochs = 50
early_stop_epoch_threshold = 3

# Training loop control parameters
no_loss_reduction_epoch_counter = 0
min_loss = np.inf
min_loss_model_weights = None
history = []
iterations_per_epoch = int(math.ceil(len(datasets['train']) // batch_size))
min_epoch_number = 1
epoch_start_time = 0

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
ncf.to(device)
print(f'Device configured: {device}')

# Configure loss and optimizer
loss_criterion = nn.MSELoss(reduction='sum')
optimizer = optim.Adam(ncf.parameters(), lr=lr, weight_decay=wd)

# Training loop - iterate over epochs, with early stopping
print(f'Starting training loop...')
training_start_time = time.perf_counter()
for epoch in range(max_epochs):
  stats = {'epoch': epoch + 1, 'total': max_epochs}
  epoch_start_time = time.perf_counter()

  for phase in ('train', 'test'):
    is_training = phase == 'train'
    ncf.train(is_training)
    running_loss = 0.0
    n_batches = 0
      
    for x_batch, y_batch in DatasetBatchIterator(datasets[phase][0], datasets[phase][1], batch_size=batch_size, shuffle=is_training):
      x_batch, y_batch = x_batch.to(device), y_batch.to(device)
      optimizer.zero_grad()

      with torch.set_grad_enabled(is_training):
        outputs = ncf(x_batch[:, 0], x_batch[:, 1])
        loss = loss_criterion(outputs, y_batch)

        if is_training:
          loss.backward()
          optimizer.step()
          
      running_loss += loss.item()
        
    epoch_loss = running_loss / len(datasets[phase][0])
    stats[phase] = epoch_loss
    history.append(stats)
    
    # Handle early stopping
    if phase == 'test':
      stats['time'] = time.perf_counter() - epoch_start_time
      print('Epoch [{epoch:03d}/{total:03d}][Time:{time:.2f} sec] Train Loss: {train:.4f} / Validation Loss: {test:.4f}'.format(**stats))
      if epoch_loss < min_loss:
        min_loss = epoch_loss
        min_loss_model_weights = copy.deepcopy(ncf.state_dict())
        no_loss_reduction_epoch_counter = 0
        min_epoch_number = epoch + 1
      else:
        no_loss_reduction_epoch_counter += 1
  if no_loss_reduction_epoch_counter >= early_stop_epoch_threshold:
    print(f'Early stopping applied. Minimal epoch: {min_epoch_number}')
    break

print(f'Training completion duration: {(time.perf_counter() - training_start_time):.2f} sec. Validation Loss: {min_loss}')

ncf.load_state_dict(min_loss_model_weights)
ncf.eval()
groud_truth, predictions = [], []
predicted_labels, true_labels = [], []

threshold = 3.0

with torch.no_grad():
    for x_batch, y_batch in DatasetBatchIterator(datasets['test'][0], datasets['test'][1], batch_size=batch_size, shuffle=False):
      x_batch, y_batch = x_batch.to(device), y_batch.to(device)
      outputs = ncf(x_batch[:, 0], x_batch[:, 1])
      groud_truth.extend(y_batch.tolist())
      predictions.extend(outputs.tolist())
      predicted_labels.extend((outputs >= threshold).float().tolist())
      true_labels.extend((y_batch >= threshold).float().tolist())

groud_truth = np.asarray(groud_truth).ravel()
predictions = np.asarray(predictions).ravel()

groud_truth = np.asarray(groud_truth).ravel()
predictions = np.asarray(predictions).ravel()
predicted_labels = np.asarray(predicted_labels).ravel()
true_labels = np.asarray(true_labels).ravel()

RMSE = np.sqrt(np.mean((predictions - groud_truth)**2))
precision = precision_score(true_labels, predicted_labels)
recall = recall_score(true_labels, predicted_labels)
print(f'Final RMSE: {RMSE:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall: {recall:.4f}')

history_df = pd.DataFrame(history)
history_df.drop(columns=['total', 'time'], inplace=True)

plt.figure(figsize=(12, 6))
plt.plot(history_df['epoch'], history_df['train'], label='Train Loss', color='blue', marker='o')
plt.plot(history_df['epoch'], history_df['test'], label='Test Loss', color='red', marker='x')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Learning Curves (Train vs. Test Loss)')
plt.legend()
plt.grid(True)
plt.show()

model = NeuralColabFilteringNet(user_count, movie_count)

def get_user_recommendations(user_id, model, movies, num_recommendations=5):
    rated_movies = ratings[ratings['userId'] == user_id]['movieId'].values
    all_movie_ids = set(range(movie_count))
    unrated_movie_ids = list(all_movie_ids - set(rated_movies))

    if len(unrated_movie_ids) == 0:
        return "You have no unrated movies to get recommendations for."

    user_ids = torch.LongTensor([user_id] * len(unrated_movie_ids)).to(device)
    movie_ids = torch.LongTensor(unrated_movie_ids).to(device)
    
    model.eval()
    with torch.no_grad():
        predictions = model(user_ids, movie_ids).cpu().numpy().flatten()

    recommended_movie_indices = np.argsort(predictions)[::-1][:num_recommendations]
    recommended_movie_ids = np.array(unrated_movie_ids)[recommended_movie_indices]

    recommended_movies = movies[movies['movieId'].isin(recommended_movie_ids)]
    
    return recommended_movies

ratings_row = randrange(0, len(datasets['test'][0]) - 1)
test_user = int(datasets['test'][0].iloc[ratings_row].userId)
test_movie = int(datasets['test'][0].iloc[ratings_row].movieId)
actual_rating = datasets['test'][1].iloc[ratings_row]

ncf.to('cpu')
ncf.eval()
predicted_rating = ncf(torch.tensor([test_user]), torch.tensor([test_movie]))
print(f"Dry run prediction for user-id:{test_user} and movie-id:{test_movie} is: {predicted_rating[0][0]}, actual rating is: {actual_rating}")

user_id_input = int(input("Enter your user ID to log in: "))
recommended_movies = get_user_recommendations(user_id_input, model, movies)

print(f"Personalized recommendations for user {user_id_input}:")
if isinstance(recommended_movies, str):
    print(recommended_movies)
else:
    for idx, movie in recommended_movies.iterrows():
        print(f"Movie: {movie['title']}, Genre: {movie['genres']}")

