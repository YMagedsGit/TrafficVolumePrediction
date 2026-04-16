# Import the relevant libraries
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import math
from sklearn.preprocessing import StandardScaler


# Read the traffic data from the CSV training and test files
train_scaled_df = pd.read_csv('train_scaled.csv',date_parser='date_time')
test_scaled_df = pd.read_csv('test_scaled.csv',date_parser='date_time')

# Convert the DataFrame to NumPy arrays
train_scaled = train_scaled_df.to_numpy()
test_scaled = test_scaled_df.to_numpy()
# Copy the data to work with
train_df = train_scaled_df.copy()
# The date columns were scaled between 0 and 1 so we are getting them back
train_df['month_real'] = round(train_df['month']*11+1)
train_df['day_of_mounth_real'] = round(train_df['day_of_month']*30+1)
train_df['hour_real'] = round(train_df['hour_of_day']*23)
train_df['day_of_week_real'] = round(train_df['day_of_week']*6)
train_df['year_dummy'] = 2020
# Turning the date into a datetime so i can sort by it 
train_df['datetime'] = pd.to_datetime({'year': 2020,
                                      'month': train_df['month_real'],
                                      'day': train_df['day_of_mounth_real'],
                                      'hour':train_df['hour_real'] })
train_df = train_df.sort_values("datetime").reset_index(drop=True)
# Grouping by time because there are a lot of dupuilicate times
df_hourly = train_df.groupby("datetime").mean().reset_index()

# Making sure that the shift between the time is only one hour so it can be 
# continous time series
df_hourly = df_hourly[df_hourly['datetime'].diff()=='P0DT1H0M0S']
# Cyclic Encoding the date columns so the model will be able to tell that
# 23:00 and 00:00 are close to each other
def encode(data, col, max_val):
    data[col + '_sin'] = np.sin(2 * np.pi * data[col]/max_val)
    data[col + '_cos'] = np.cos(2 * np.pi * data[col]/max_val)
    return data

df_hourly = encode(df_hourly,'hour_real',23)
df_hourly = encode(df_hourly,'day_of_mounth_real',31)
df_hourly = encode(df_hourly,'month_real',12)

#  Turning the training dataset into training and validation to make sure we aren't
# overfitting the model
df_model = df_hourly.drop(columns=["datetime"])

n = len(df_model)

train_end = int(0.85 * n) #85% of the data for training
val_end = int(n)

train_df = df_model.iloc[:train_end]
val_df   = df_model.iloc[train_end:val_end]

# Scaling the data
continuous_cols = [
    "traffic_volume",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all"
]

scaler = StandardScaler()
train_df[continuous_cols] = scaler.fit_transform(train_df[continuous_cols])

val_df[continuous_cols] = scaler.transform(val_df[continuous_cols])

# Creating sequneces so time can make sense in the data

train_data = train_df.values
val_data = val_df.values
target_index = train_df.columns.get_loc("traffic_volume")
def create_sequences(data, target_index, window_size=24):
    X, y = [], []
    
    for i in range(window_size, len(data)):
        X.append(data[i-window_size:i])
        y.append(data[i, target_index])
        
    return np.array(X), np.array(y)
window_size = 24

X_train, y_train = create_sequences(train_data, target_index, window_size)
X_val, y_val = create_sequences(val_data, target_index, window_size)

# Finally turning the data to tensors so we can work with pytorch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
# Reading the dataset into torch (making a dataloader)
class TrafficDataset():
    def __init__(self, X, y):
        self.X = X
        self.y = y
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
batch_size = 64

train_loader = DataLoader(TrafficDataset(X_train, y_train),
                          batch_size=batch_size,
                          shuffle=False)

val_loader = DataLoader(TrafficDataset(X_val, y_val),
                        batch_size=batch_size,
                        shuffle=False)
# The model
# The choice of LSTM was becasue traffic is mostly sequential , Autocorrelated 
# and it can be influenced by weather and holidays
# LSTM with its cabability of long term memory can handle those
# Since it's sequential the short term memory will be able to work as it will 
# remeber the last hour and rush hours that are done daily
# We could also use GRU 
class TrafficVolume(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, dropout=0.2):
        super(TrafficVolume, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )
        
        self.fc = nn.Linear(hidden_size, 1)
        
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :] 
        out = self.fc(out)
        return out
input_size = X_train.shape[2]

traffic_model = TrafficVolume(input_size).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(traffic_model.parameters(), lr=0.001)

# Training 
epochs = 4
for epoch in range(epochs):
    
    traffic_model.train()
    train_loss = 0
    
    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        outputs = traffic_model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
    
    traffic_model.eval()
    val_loss = 0
    
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            outputs = traffic_model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item()
    
    print(f"Epoch {epoch+1}/{epochs} | "
          f"Train Loss: {train_loss/len(train_loader):.4f} | "
          f"Val Loss: {val_loss/len(val_loader):.4f}")

final_training_loss = loss
print(final_training_loss.item())

# Now we need to do everything that was done before but by quickly for the 
# testing
def create_sequences_fast(data, window_size):
    # data shape: (n_samples, n_features)
    # Output shape: (n_samples - window_size, window_size, n_features)
    shape = (data.shape[0] - window_size, window_size, data.shape[1])
    strides = (data.strides[0], data.strides[0], data.strides[1])
    X = np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)
    y = data[window_size:, target_index]
    return X, y
# 1. Direct DateTime conversion
test_df = test_scaled_df.copy()
test_df['month_real'] = round(test_df['month']*11+1)
test_df['day_of_mounth_real'] = round(test_df['day_of_month']*30+1)
test_df['hour_real'] = round(test_df['hour_of_day']*23)
test_df['day_of_week_real'] = round(test_df['day_of_week']*6)
test_df['year'] = 2020

test_df['datetime'] = pd.to_datetime({'year': 2020,
                                      'month': test_df['month_real'],
                                      'day': test_df['day_of_mounth_real'],
                                      'hour':test_df['hour_real'] })
test_df = test_df.sort_values("datetime").groupby("datetime").mean().reset_index()

# 2. Vectorized Cyclic Encoding
for col, max_val in [('hour_real', 23), ('day_of_mounth_real', 31), ('month_real', 12)]:
    test_df[f'{col}_sin'] = np.sin(2 * np.pi * test_df[col] / max_val)
    test_df[f'{col}_cos'] = np.cos(2 * np.pi * test_df[col] / max_val)

# 3. Transform (Don't Fit Only when training do we fit)
test_df[continuous_cols] = scaler.transform(test_df[continuous_cols])

# 4. Fast Windowing
X_test, y_test = create_sequences_fast(test_df.drop(columns=['datetime']).values, window_size)

# 5. Move to Tensor in one block
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(device)

def evaluate_model(model, test_loader, criterion, device):
    model.eval()  # Set to evaluation mode
    test_loss = 0.0
    all_predictions = []
    all_targets = []

    with torch.no_grad():  # Disable gradient calculation
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item() * inputs.size(0)
            
            # Move to CPU for analysis/plotting
            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    # Consolidate results
    average_loss = test_loss / len(test_loader.dataset)
    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    return average_loss, predictions, targets

# Execution
test_loader = DataLoader(TrafficDataset(X_test, y_test),
                          batch_size=batch_size,
                          shuffle=False)
test_loss, preds, actuals = evaluate_model(traffic_model, test_loader, criterion, device)
test_mse = test_loss
print(f"Test MSE: {test_loss:.4f}")

