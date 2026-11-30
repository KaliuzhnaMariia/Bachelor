import os
import time
import math
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score
import torch
from torch import nn
from torch import optim

# Create folders for saving results
os.makedirs("checkpoints", exist_ok=True)
os.makedirs("plots", exist_ok=True)

# 1. Data loading
def load_data():
    data_path = Path(__file__).parent / 'ml-20m'
    print("Loading base datasets into memory...")
    ratings = pd.read_csv(data_path / 'ratings.csv')
    movies = pd.read_csv(data_path / 'movies.csv')
    
    print("Processing genres for the Wide component (Multi-Hot Encoding)...")
    genres_df = movies['genres'].str.get_dummies(sep='|')
    movies_with_genres = pd.concat([movies[['movieId']], genres_df], axis=1)
    
    genre_columns = list(genres_df.columns)
    return ratings, movies_with_genres, genre_columns

# 2. Model architecture (Wide & Deep)
class WideAndDeepNet(nn.Module):
    def __init__(self, user_count, movie_count, num_genres, embedding_size=64,
                 hidden_layers=(128, 64, 32, 16, 8), dropout_rate=0.2, output_range=(1, 5)):
        super().__init__()
        
        self.user_hash_size = user_count
        self.movie_hash_size = movie_count

        # --- DEEP PART (NCF-like) ---
        self.user_embedding = nn.Embedding(user_count, embedding_size)
        self.movie_embedding = nn.Embedding(movie_count, embedding_size)
        self.deep_mlp = self._gen_mlp(embedding_size * 2, hidden_layers, dropout_rate)
        
        # --- WIDE PART (Linear) ---
        self.wide_linear = nn.Linear(num_genres, 1)
        
        # --- COMBINED ---
        self.final_sigmoid = nn.Sigmoid()
        
        self.norm_min = min(output_range)
        self.norm_range = abs(output_range[0] - output_range[1]) + 1
        self._init_weights()

    def _gen_mlp(self, input_dim, layers, dropout_rate):
        seq = []
        curr_dim = input_dim
        for h in layers:
            seq.append(nn.Linear(curr_dim, h))
            seq.append(nn.ReLU())
            if dropout_rate: 
                seq.append(nn.Dropout(dropout_rate))
            curr_dim = h
        seq.append(nn.Linear(curr_dim, 1)) # Output is 1-dimensional
        return nn.Sequential(*seq)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)
        self.user_embedding.weight.data.uniform_(-0.05, 0.05)
        self.movie_embedding.weight.data.uniform_(-0.05, 0.05)

    def forward(self, ids, wide_features):
        # Forward pass through Deep part
        user_emb = self.user_embedding(ids[:, 0] % self.user_hash_size)
        movie_emb = self.movie_embedding(ids[:, 1] % self.movie_hash_size)
        deep_in = torch.cat([user_emb, movie_emb], dim=1)
        deep_out = self.deep_mlp(deep_in)
        
        # Forward pass through Wide part
        wide_out = self.wide_linear(wide_features)
        
        # Combine both parts
        combined = deep_out + wide_out
        out = self.final_sigmoid(combined)
        return out * self.norm_range + self.norm_min

class WideDeepBatchIterator:
    def __init__(self, X_ids, X_wide, Y, batch_size, shuffle=True):
        self.X_ids = np.asarray(X_ids)
        self.X_wide = np.asarray(X_wide)
        self.Y = np.asarray(Y)
        
        if shuffle:
            index = np.random.permutation(self.X_ids.shape[0])
            self.X_ids = self.X_ids[index]
            self.X_wide = self.X_wide[index]
            self.Y = self.Y[index]

        self.batch_size = batch_size
        self.n_batches = int(math.ceil(self.X_ids.shape[0] / batch_size))
        self._current = 0 

    def __iter__(self): return self
    def __next__(self): return self.next()
    def next(self):
        if self._current >= self.n_batches: raise StopIteration()
        k = self._current
        self._current += 1
        bs = self.batch_size
        
        ids_batch = torch.LongTensor(self.X_ids[k*bs:(k+1)*bs])
        wide_batch = torch.FloatTensor(self.X_wide[k*bs:(k+1)*bs])
        y_batch = torch.FloatTensor(self.Y[k*bs:(k+1)*bs])

        return ids_batch, wide_batch, y_batch.view(-1, 1)


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Device configured: {device}')

ratings_full, movies_with_genres, genre_columns = load_data()
num_genres = len(genre_columns)

target_sizes = [250_000, 500_000, 1_000_000, #2_000_000, 10_000_000, 15_000_000, 20_000_000
                ]

for size in target_sizes:
    print(f"\n{'='*50}")
    print(f"PREPARING AND TRAINING WIDE & DEEP FOR: {size:,} RECORDS")
    print(f"{'='*50}")

    # Slice ratings first to save RAM, then merge with genres
    ratings_slice = ratings_full.head(size)
    print("Merging sliced ratings with movie genres...")
    data = ratings_slice.merge(movies_with_genres, on='movieId', how='left')
    data[genre_columns] = data[genre_columns].fillna(0) # Handle missing genres safely

    user_count = data["userId"].max() + 1
    movie_count = data["movieId"].max() + 1

    X_ids = data[['userId', 'movieId']]
    X_wide = data[genre_columns]
    Y = data['rating'].astype(np.float32)

    # Split IDs and Wide features together
    X_ids_train, X_ids_test, X_wide_train, X_wide_test, Y_train, Y_test = train_test_split(
        X_ids, X_wide, Y, test_size=0.2, random_state=7
    )
    
    datasets = {
        'train': (X_ids_train, X_wide_train, Y_train), 
        'test': (X_ids_test, X_wide_test, Y_test)
    }

    print(f'Training dataset sample size: {len(X_ids_train):,} positive samples ({len(X_ids_train)/len(data)*100:.0f}%)')
    print(f'Test dataset sample size: {len(X_ids_test):,} positive samples ({len(X_ids_test)/len(data)*100:.0f}%)')
    print(f'Total dataset sample size: {len(data):,} positive samples (100%)')

    model = WideAndDeepNet(user_count, movie_count, num_genres)
    model.to(device)

    if size == target_sizes[0]:
        num_params = sum(p.numel() for p in model.parameters())
        print(f'Number of model parameters: {num_params:,}, model training size: {num_params*4/(1024**2):.2f} MB')

    # Hyperparameters
    lr = 1e-3
    wd = 1e-4
    batch_size = 2046
    max_epochs = 50
    early_stop_epoch_threshold = 3

    loss_criterion = nn.MSELoss(reduction='sum')
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    no_loss_reduction_epoch_counter = 0
    min_loss = np.inf
    min_loss_model_weights = None
    history = []
    min_epoch_number = 1

    print(f'Starting training loop...')
    training_start_time = time.perf_counter()
    
    for epoch in range(max_epochs):
        stats = {'epoch': epoch + 1, 'total': max_epochs}
        epoch_start_time = time.perf_counter()

        for phase in ('train', 'test'):
            is_training = phase == 'train'
            model.train(is_training)
            running_loss = 0.0
            
            iterator = WideDeepBatchIterator(datasets[phase][0], datasets[phase][1], datasets[phase][2], batch_size=batch_size, shuffle=is_training)
            
            for ids_batch, wide_batch, y_batch in iterator:
                ids_batch, wide_batch, y_batch = ids_batch.to(device), wide_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(is_training):
                    outputs = model(ids_batch, wide_batch)
                    loss = loss_criterion(outputs, y_batch)

                    if is_training:
                        loss.backward()
                        optimizer.step()
                        
                running_loss += loss.item()
                
            epoch_loss = running_loss / len(datasets[phase][0])
            stats[phase] = epoch_loss
            history.append(stats)
            
            if phase == 'test':
                stats['time'] = time.perf_counter() - epoch_start_time
                print('Epoch [{epoch:03d}/{total:03d}][Time:{time:.2f} sec] Train Loss: {train:.4f} / Validation Loss: {test:.4f}'.format(**stats))
                
                if epoch_loss < min_loss:
                    min_loss = epoch_loss
                    min_loss_model_weights = copy.deepcopy(model.state_dict())
                    no_loss_reduction_epoch_counter = 0
                    min_epoch_number = epoch + 1
                else:
                    no_loss_reduction_epoch_counter += 1
                    
        if no_loss_reduction_epoch_counter >= early_stop_epoch_threshold:
            print(f'Early stopping applied. Minimal epoch: {min_epoch_number}')
            break

    print(f'Training completion duration: {(time.perf_counter() - training_start_time):.2f} sec. Validation Loss: {min_loss:.4f}')

    checkpoint_filename = f"checkpoints/wide_deep_{size}.pth"
    torch.save(min_loss_model_weights, checkpoint_filename)
    print(f"WEIGHTS SAVED: {checkpoint_filename}")

    # Evaluate metrics
    model.load_state_dict(min_loss_model_weights)
    model.eval()
    ground_truth, predictions, predicted_labels, true_labels = [], [], [], []
    threshold = 3.0

    with torch.no_grad():
        iterator = WideDeepBatchIterator(datasets['test'][0], datasets['test'][1], datasets['test'][2], batch_size=batch_size, shuffle=False)
        for ids_batch, wide_batch, y_batch in iterator:
            ids_batch, wide_batch, y_batch = ids_batch.to(device), wide_batch.to(device), y_batch.to(device)
            outputs = model(ids_batch, wide_batch)
            
            ground_truth.extend(y_batch.tolist())
            predictions.extend(outputs.tolist())
            predicted_labels.extend((outputs >= threshold).float().tolist())
            true_labels.extend((y_batch >= threshold).float().tolist())

    RMSE = np.sqrt(np.mean((np.asarray(predictions).ravel() - np.asarray(ground_truth).ravel())**2))
    precision = precision_score(np.asarray(true_labels).ravel(), np.asarray(predicted_labels).ravel(), zero_division=0)
    recall = recall_score(np.asarray(true_labels).ravel(), np.asarray(predicted_labels).ravel(), zero_division=0)
    
    print(f'Final RMSE: {RMSE:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')

    # Save Loss plot
    history_df = pd.DataFrame(history)
    history_df = history_df.dropna(subset=['train', 'test']) 
    
    plt.figure(figsize=(10, 5))
    plt.plot(history_df['epoch'], history_df['train'], label='Train Loss', color='blue', marker='o')
    plt.plot(history_df['epoch'], history_df['test'], label='Test Loss', color='red', marker='x')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Learning Curves Wide & Deep (Data Size: {size:,})')
    plt.legend()
    plt.grid(True)
    
    plot_filename = f"plots/loss_curve_wide_deep_{size}.png"
    plt.savefig(plot_filename)
    plt.close() 
    print(f"PLOT SAVED: {plot_filename}\n")

    # Free memory
    del data, X_ids, X_wide, Y, X_ids_train, X_ids_test, X_wide_train, X_wide_test, Y_train, Y_test, datasets

print("All Wide & Deep models have been successfully trained and saved!")
