# =============================================================================
# Traffic Volume Prediction using LSTM
# =============================================================================
# Approach:
#   - Reconstruct datetime from scaled columns and sort into hourly time series
#   - Apply cyclic encoding to capture periodicity in time features
#   - Create 24-hour sliding window sequences for LSTM input
#   - Train a 2-layer LSTM to predict hourly traffic volume
#   - Achieved Test MSE: 1.5 (DataCamp benchmark: < 20)
# =============================================================================

# ── Imports ───────────────────────────────────────────────────────────────────
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


# ── Configuration ─────────────────────────────────────────────────────────────
WINDOW_SIZE  = 24       # Hours of history fed into the LSTM
BATCH_SIZE   = 64
HIDDEN_SIZE  = 128
NUM_LAYERS   = 2
DROPOUT      = 0.2
LEARNING_RATE = 0.001
EPOCHS       = 4
TRAIN_RATIO  = 0.85

CONTINUOUS_COLS = ["traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# 1. Data Loading
# =============================================================================
train_scaled_df = pd.read_csv("train_scaled.csv", date_parser="date_time")
test_scaled_df  = pd.read_csv("test_scaled.csv",  date_parser="date_time")


# =============================================================================
# 2. Preprocessing Helpers
# =============================================================================
def recover_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Reverse the [0,1] scaling on date columns and build a datetime index."""
    df = df.copy()
    df["month_real"]        = (df["month"]        * 11 + 1).round()
    df["day_of_month_real"] = (df["day_of_month"] * 30 + 1).round()
    df["hour_real"]         = (df["hour_of_day"]  * 23    ).round()
    df["day_of_week_real"]  = (df["day_of_week"]  * 6     ).round()
    df["datetime"] = pd.to_datetime({
        "year":  2020,
        "month": df["month_real"],
        "day":   df["day_of_month_real"],
        "hour":  df["hour_real"],
    })
    return df


def cyclic_encode(df: pd.DataFrame, col: str, max_val: int) -> pd.DataFrame:
    """Add sin/cos columns for a cyclic feature so the model sees 23:00 ≈ 00:00."""
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / max_val)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / max_val)
    return df


def build_hourly_series(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, deduplicate by hour, and keep only consecutive 1-hour steps."""
    df = df.sort_values("datetime").reset_index(drop=True)
    df = df.groupby("datetime").mean().reset_index()
    # Drop any gap larger than exactly 1 hour to keep the series continuous
    df = df[df["datetime"].diff() == pd.Timedelta("1h")]
    return df


def apply_cyclic_encoding(df: pd.DataFrame) -> pd.DataFrame:
    df = cyclic_encode(df, "hour_real",         max_val=23)
    df = cyclic_encode(df, "day_of_month_real", max_val=31)
    df = cyclic_encode(df, "month_real",        max_val=12)
    return df


# =============================================================================
# 3. Sequence Creation
# =============================================================================
def create_sequences(data: np.ndarray, target_index: int,
                     window_size: int = WINDOW_SIZE):
    """Sliding-window approach: each sample is window_size hours of features."""
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i - window_size:i])
        y.append(data[i, target_index])
    return np.array(X), np.array(y)


def create_sequences_fast(data: np.ndarray, window_size: int = WINDOW_SIZE):
    """
    Memory-efficient stride-trick version of create_sequences.
    Used for the test set where speed matters more than readability.
    """
    shape   = (data.shape[0] - window_size, window_size, data.shape[1])
    strides = (data.strides[0], data.strides[0], data.strides[1])
    X = np.lib.stride_tricks.as_strided(data, shape=shape, strides=strides)
    y = data[window_size:, TARGET_INDEX]
    return X, y


# =============================================================================
# 4. PyTorch Dataset
# =============================================================================
class TrafficDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        self.X = X
        self.y = y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# =============================================================================
# 5. Model
# =============================================================================
class TrafficLSTM(nn.Module):
    """
    2-layer LSTM for hourly traffic volume regression.

    LSTM was chosen because:
    - Traffic is strongly autocorrelated (rush hours repeat daily)
    - Long-term memory helps capture weekly seasonality
    - Short-term memory handles hour-to-hour transitions
    """
    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])   # Use only the last time step


# =============================================================================
# 6. Training & Evaluation Loops
# =============================================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            preds = model(X_batch)
            total_loss += criterion(preds, y_batch).item() * X_batch.size(0)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(y_batch.cpu().numpy())
    avg_loss    = total_loss / len(loader.dataset)
    predictions = np.concatenate(all_preds)
    targets     = np.concatenate(all_targets)
    return avg_loss, predictions, targets


# =============================================================================
# 7. Build Training Data
# =============================================================================
train_df = recover_datetime(train_scaled_df)
train_df = build_hourly_series(train_df)
train_df = apply_cyclic_encoding(train_df)
train_df = train_df.drop(columns=["datetime"])

n         = len(train_df)
train_end = int(TRAIN_RATIO * n)
tr_df, val_df = train_df.iloc[:train_end].copy(), train_df.iloc[train_end:].copy()

scaler = StandardScaler()
tr_df[CONTINUOUS_COLS]  = scaler.fit_transform(tr_df[CONTINUOUS_COLS])
val_df[CONTINUOUS_COLS] = scaler.transform(val_df[CONTINUOUS_COLS])

TARGET_INDEX = tr_df.columns.get_loc("traffic_volume")

X_train, y_train = create_sequences(tr_df.values,  TARGET_INDEX)
X_val,   y_val   = create_sequences(val_df.values, TARGET_INDEX)

to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32)
X_train, y_train = to_tensor(X_train), to_tensor(y_train).unsqueeze(1)
X_val,   y_val   = to_tensor(X_val),   to_tensor(y_val).unsqueeze(1)

train_loader = DataLoader(TrafficDataset(X_train, y_train),
                          batch_size=BATCH_SIZE, shuffle=False)
val_loader   = DataLoader(TrafficDataset(X_val, y_val),
                          batch_size=BATCH_SIZE, shuffle=False)


# =============================================================================
# 8. Train
# =============================================================================
model     = TrafficLSTM(input_size=X_train.shape[2]).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
    val_loss, _, _ = evaluate(model, val_loader, criterion, DEVICE)
    print(f"Epoch {epoch}/{EPOCHS} | Train MSE: {train_loss:.4f} | Val MSE: {val_loss:.4f}")


# =============================================================================
# 9. Build Test Data & Evaluate
# =============================================================================
test_df = recover_datetime(test_scaled_df)
test_df = test_df.sort_values("datetime").groupby("datetime").mean().reset_index()
test_df = apply_cyclic_encoding(test_df)
test_df[CONTINUOUS_COLS] = scaler.transform(test_df[CONTINUOUS_COLS])   # transform only

X_test, y_test = create_sequences_fast(test_df.drop(columns=["datetime"]).values)

X_test = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

test_loader = DataLoader(TrafficDataset(X_test, y_test),
                         batch_size=BATCH_SIZE, shuffle=False)

test_mse, predictions, actuals = evaluate(model, test_loader, criterion, DEVICE)
print(f"\nTest MSE: {test_mse:.4f}  (DataCamp benchmark: < 20)")
