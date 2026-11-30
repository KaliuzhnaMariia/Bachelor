import os
import time
import json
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
    data_path = Path(__file__).parent.parent / 'data' / 'ml-20m'
    # Read files completely only once to save time
    print("Loading full dataset into memory...")
    ratings = pd.read_csv(data_path / 'ratings.csv')
    movies = pd.read_csv(data_path / 'movies.csv')
    return ratings, movies

# 2. Model architecture
class NeuralColabFilteringNet(nn.Module):
    def __init__(self, user_count, movie_count, embedding_size=64,
                 hidden_layers=(128, 64, 32, 16, 8), dropout_rate=None, output_range=(1, 5)):
        super().__init__()
        self.user_hash_size = user_count
        self.movie_hash_size = movie_count
        self.user_embedding = nn.Embedding(user_count, embedding_size)
        self.movie_embedding = nn.Embedding(movie_count, embedding_size)
        self.MLP = self._gen_MLP(embedding_size, hidden_layers, dropout_rate)
        if dropout_rate:
            self.dropout = nn.Dropout(dropout_rate)
        
        self.norm_min = min(output_range)
        self.norm_range = abs(output_range[0] - output_range[1]) + 1
        self._init_params()

    def _gen_MLP(self, embedding_size, hidden_layers_units, dropout_rate):
        assert (embedding_size * 2) == hidden_layers_units[0], "First input layer units must be twice the embedding size!"
        hidden_layers = []
        input_units = hidden_layers_units[0]
        for num_units in hidden_layers_units[1:]:
            hidden_layers.append(nn.Linear(input_units, num_units))
            hidden_layers.append(nn.ReLU())
            if dropout_rate:
                hidden_layers.append(nn.Dropout(dropout_rate))
            input_units = num_units
        hidden_layers.append(nn.Linear(hidden_layers_units[-1], 1))
        hidden_layers.append(nn.Sigmoid())
        return nn.Sequential(*hidden_layers)

    def _init_params(self):
        def weights_init(m):
            if type(m) == nn.Linear:
                torch.nn.init.xavier_uniform_(m.weight)
                m.bias.data.fill_(0.01)
        self.user_embedding.weight.data.uniform_(-0.05, 0.05)
        self.movie_embedding.weight.data.uniform_(-0.05, 0.05)
        self.MLP.apply(weights_init)

    def forward(self, user_id, movie_id):
        user_features = self.user_embedding(user_id % self.user_hash_size)
        movie_features = self.movie_embedding(movie_id % self.movie_hash_size)
        x = torch.cat([user_features, movie_features], dim=1)
        if hasattr(self, 'dropout'):
            x = self.dropout(x)
        x = self.MLP(x)
        return x * self.norm_range + self.norm_min

class DatasetBatchIterator:
    def __init__(self, X, Y, batch_size, shuffle=True):
        self.X = np.asarray(X)
        self.Y = np.asarray(Y)
        if shuffle:
            index = np.random.permutation(X.shape[0])
            self.X = self.X[index]
            self.Y = self.Y[index]
        self.batch_size = batch_size
        self.n_batches = int(math.ceil(X.shape[0] / batch_size))
        self._current = 0 
        
    def __iter__(self): return self
    def __next__(self): return self.next()
    def next(self):
        if self._current >= self.n_batches: raise StopIteration()
        k = self._current
        self._current += 1
        bs = self.batch_size
        X_batch = torch.LongTensor(self.X[k*bs:(k + 1)*bs])
        Y_batch = torch.FloatTensor(self.Y[k*bs:(k + 1)*bs])
        return X_batch, Y_batch.view(-1, 1)

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print(f'Device configured: {device}')

ratings_full, movies = load_data()

# Target dataset sizes for generating checkpoints
target_sizes = [250_000, 500_000, 1_000_000, #2_000_000, 10_000_000, 15_000_000, 20_000_000
                ]

for size in target_sizes:
    print(f"\n{'='*50}")
    print(f"PREPARING AND TRAINING FOR DATASET SIZE: {size:,} RECORDS")
    print(f"{'='*50}")

    # Slice the required number of rows
    ratings = ratings_full.head(size)
    
    # Use .max() + 1 to avoid IndexError in nn.Embedding
    user_count = ratings["userId"].max() + 1
    movie_count = ratings["movieId"].max() + 1

    X = ratings[['userId','movieId']]
    Y = ratings['rating'].astype(np.float32)

    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=7)
    datasets = {'train': (X_train, Y_train), 'test': (X_test, Y_test)}

    print(f'Training dataset sample size: {len(X_train):,} positive samples ({len(X_train)/len(X)*100:.0f}%)')
    print(f'Test dataset sample size: {len(X_test):,} positive samples ({len(X_test)/len(X)*100:.0f}%)')
    print(f'Total dataset sample size: {len(X):,} positive samples (100%)')

    # Initialize model for the specific data size
    ncf = NeuralColabFilteringNet(user_count, movie_count)
    ncf.to(device)

    # Print model architecture info for the first iteration only to avoid spam
    if size == target_sizes[0]:
        num_params = sum(p.numel() for p in ncf.parameters())
        print(f'Number of model parameters: {num_params:,}, model training size: {num_params*4/(1024**2):.2f} MB')

    # Hyperparameters
    lr = 1e-3
    wd = 1e-4
    batch_size = 2046
    max_epochs = 50
    early_stop_epoch_threshold = 3

    loss_criterion = nn.MSELoss(reduction='sum')
    optimizer = optim.Adam(ncf.parameters(), lr=lr, weight_decay=wd)

    no_loss_reduction_epoch_counter = 0
    min_loss = np.inf
    min_loss_model_weights = None
    history = []
    min_epoch_number = 1

    print(f'Starting training loop...')
    training_start_time = time.perf_counter()
    
    # Epoch loop
    for epoch in range(max_epochs):
        stats = {'epoch': epoch + 1, 'total': max_epochs}
        epoch_start_time = time.perf_counter()

        for phase in ('train', 'test'):
            is_training = phase == 'train'
            ncf.train(is_training)
            running_loss = 0.0
            
            iterator = DatasetBatchIterator(datasets[phase][0], datasets[phase][1], batch_size=batch_size, shuffle=is_training)
            for x_batch, y_batch in iterator:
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
            
            # Early stopping handling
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

    print(f'Training completion duration: {(time.perf_counter() - training_start_time):.2f} sec. Validation Loss: {min_loss:.4f}')

    # Save checkpoint
    checkpoint_filename = f"checkpoints/ncf_{size}.pth"
    torch.save(min_loss_model_weights, checkpoint_filename)
    print(f"WEIGHTS SAVED: {checkpoint_filename}")

    # Evaluate metrics on the best weights
    ncf.load_state_dict(min_loss_model_weights)
    ncf.eval()
    ground_truth, predictions, predicted_labels, true_labels = [], [], [], []
    threshold = 3.0

    with torch.no_grad():
        iterator = DatasetBatchIterator(datasets['test'][0], datasets['test'][1], batch_size=batch_size, shuffle=False)
        for x_batch, y_batch in iterator:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            outputs = ncf(x_batch[:, 0], x_batch[:, 1])
            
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
    
# Зберігаємо метрики у JSON
    metrics_data = {
        "RMSE": round(float(RMSE), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4)
    }
    
    metrics_filename = f"checkpoints/metrics_ncf_{size}.json" 
    with open(metrics_filename, "w") as f:
        json.dump(metrics_data, f)

    # Save Loss plot (instead of showing it on screen)
    history_df = pd.DataFrame(history)
    history_df = history_df.dropna(subset=['train', 'test']) # Drop empty rows if any
    
    plt.figure(figsize=(10, 5))
    plt.plot(history_df['epoch'], history_df['train'], label='Train Loss', color='blue', marker='o')
    plt.plot(history_df['epoch'], history_df['test'], label='Test Loss', color='red', marker='x')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'Learning Curves (Data Size: {size:,})')
    plt.legend()
    plt.grid(True)
    
    plot_filename = f"plots/loss_curve_ncf_{size}.png"
    plt.savefig(plot_filename)
    plt.close()
    print(f"PLOT SAVED: {plot_filename}\n")

print("All models have been successfully trained and saved!")