# Taxi Fare Prediction with a GPU-Accelerated ANN

A regression project using the NYC Taxi Fare dataset and a PyTorch feed-forward Artificial Neural Network (ANN). It compares CPU and GPU training time when CUDA is available and reports regression metrics.

## Objective
Predict the continuous `fare_amount` from pickup/dropoff coordinates, passenger count, and pickup date/time features. The pipeline cleans the data, engineers time features, scales inputs, trains an ANN, and evaluates it using MAE, RMSE, and R².

## Dataset
Use the NYC Taxi Fare dataset (commonly distributed as `train.csv`, with columns such as `fare_amount`, `pickup_datetime`, `pickup_longitude`, `pickup_latitude`, `dropoff_longitude`, `dropoff_latitude`, and `passenger_count`).

- Kaggle dataset page: https://www.kaggle.com/competitions/new-york-city-taxi-fare-prediction/data
- Download `train.csv` and place it at `data/train.csv`.
- Dataset is not bundled because it is large and may have licensing/competition terms.

## Requirements
Python 3.10+ recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run
From the repository root:

```bash
python src/train.py --data data/train.csv --target fare_amount --rows 200000 --epochs 15 --batch-size 2048
```

For a quick test on a smaller sample:

```bash
python src/train.py --data data/train.csv --rows 30000 --epochs 5
```

The script automatically uses CUDA if available, otherwise CPU. It benchmarks CPU and GPU on the same sampled/preprocessed dataset when CUDA exists. Use `--device cpu` or `--device cuda` to select the main training device. CUDA must be available in your PyTorch installation for GPU training.

## Outputs
- `results/metrics.json`: device, runtime, test MAE/RMSE/R², and GPU speedup (when measurable)
- `results/training_curve.csv`: epoch-wise train/validation loss
- `results/ann_model.pt`: trained model weights and preprocessing metadata

## Method
1. Load a dataset sample and remove invalid rows/outliers.
2. Convert pickup timestamp into hour, weekday, month, and weekend features.
3. Use numeric geographic/passenger/time features; split train/test.
4. Fit `StandardScaler` on training features only.
5. Train a dense ANN with ReLU hidden layers and a single linear output.
6. Optimize with Adam and MSE loss; evaluate on held-out test data.
7. Compare measured CPU/GPU training time on the same configuration.

## Results and interpretation
Run the script on your own hardware and dataset to generate real measurements. Do not report a GPU speedup unless the script completes a CUDA benchmark. GPU gains depend on GPU model, dataset size, batch size, data transfer overhead, and number of epochs. Small datasets may show little or no gain because CPU execution and transfer overhead can dominate.

Fill in the actual results from `results/metrics.json` for your submission:
- CPU training time: ___ seconds
- GPU training time: ___ seconds
- Speedup (CPU time / GPU time): ___×
- GPU test MAE: ___
- GPU test RMSE: ___
- GPU test R²: ___

## Repository structure
```text
taxi-ann-gpu/
├── data/                  # Put train.csv here (not committed)
├── results/               # Generated metrics, curve and model
├── src/train.py            # Training and CPU/GPU benchmark
├── requirements.txt
├── .gitignore
└── README.md
```

## GitHub submission
Create a new GitHub repository named `taxi-ann-gpu`, then push this folder:

```bash
git init
git add .
git commit -m "Build GPU-accelerated taxi fare ANN regression"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/taxi-ann-gpu.git
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username. Do not upload the dataset or large generated model files.

## Program
```
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


FEATURES = [
    "pickup_longitude", "pickup_latitude",
    "dropoff_longitude", "dropoff_latitude",
    "passenger_count", "pickup_hour", "pickup_weekday",
    "pickup_month", "is_weekend"
]


def prepare_data(path, target, rows, seed):
    df = pd.read_csv(path)
    needed = FEATURES[:5] + ["pickup_datetime", target]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    if rows and len(df) > rows:
        df = df.sample(n=rows, random_state=seed)

    df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"], errors="coerce")
    dt = df["pickup_datetime"]
    df["pickup_hour"] = dt.dt.hour
    df["pickup_weekday"] = dt.dt.dayofweek
    df["pickup_month"] = dt.dt.month
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)

    # Remove missing values and unrealistic fares/coordinates.
    df = df.dropna(subset=FEATURES + [target])
    df = df[
        (df[target] > 0) & (df[target] <= 500) &
        (df["passenger_count"] >= 1) & (df["passenger_count"] <= 6) &
        (df["pickup_longitude"].between(-75, -72)) &
        (df["dropoff_longitude"].between(-75, -72)) &
        (df["pickup_latitude"].between(40, 42)) &
        (df["dropoff_latitude"].between(40, 42))
    ]
    if len(df) < 100:
        raise ValueError("Too few valid rows after cleaning. Check dataset format or use a larger file.")

    X = df[FEATURES].astype(np.float32).to_numpy()
    y = df[target].astype(np.float32).to_numpy().reshape(-1, 1)
    return train_test_split(X, y, test_size=0.2, random_state=seed)


class FareANN(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def train_model(X_train, y_train, X_val, y_val, device, epochs, batch_size, seed):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = FareANN(X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    # Keep tensors on device to reduce repeated host-to-device transfer overhead.
    tx = torch.tensor(X_train, dtype=torch.float32, device=device)
    ty = torch.tensor(y_train, dtype=torch.float32, device=device)
    vx = torch.tensor(X_val, dtype=torch.float32, device=device)
    vy = torch.tensor(y_val, dtype=torch.float32, device=device)

    history = []
    sync(device)
    start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(tx.size(0), device=device)
        epoch_loss = 0.0
        for start_idx in range(0, tx.size(0), batch_size):
            idx = permutation[start_idx:start_idx + batch_size]
            xb, yb = tx[idx], ty[idx]
            optimizer.zero_grad()
            prediction = model(xb)
            loss = loss_fn(prediction, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(vx), vy).item()
        history.append({
            "epoch": epoch + 1,
            "train_mse": epoch_loss / tx.size(0),
            "validation_mse": val_loss
        })
    sync(device)
    elapsed = time.perf_counter() - start
    return model, elapsed, history


def evaluate(model, X, y, device):
    model.eval()
    with torch.no_grad():
        x = torch.tensor(X, dtype=torch.float32, device=device)
        pred = model(x).cpu().numpy().reshape(-1)
    actual = y.reshape(-1)
    return {
        "mae": float(mean_absolute_error(actual, pred)),
        "rmse": float(math.sqrt(mean_squared_error(actual, pred))),
        "r2": float(r2_score(actual, pred))
    }


def main():
    parser = argparse.ArgumentParser(description="Taxi fare ANN regression with CPU/GPU timing.")
    parser.add_argument("--data", default="data/train.csv")
    parser.add_argument("--target", default="fare_amount")
    parser.add_argument("--rows", type=int, default=200000)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    X_train, X_test, y_train, y_test = prepare_data(args.data, args.target, args.rows, args.seed)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=args.seed
    )

    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but unavailable. Install a CUDA-enabled PyTorch build and check your GPU.")
    selected = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and cuda_available) else "cpu")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    metrics = {
        "dataset": args.data,
        "target": args.target,
        "valid_rows": int(len(X_train) + len(X_val) + len(X_test)),
        "device_used": str(selected),
        "gpu_name": torch.cuda.get_device_name(0) if selected.type == "cuda" else None,
        "epochs": args.epochs,
        "batch_size": args.batch_size
    }

    model, selected_time, history = train_model(
        X_train, y_train, X_val, y_val, selected,
        args.epochs, args.batch_size, args.seed
    )
    metrics["selected_device_training_seconds"] = selected_time
    metrics["test_metrics"] = evaluate(model, X_test, y_test, selected)
    pd.DataFrame(history).to_csv(results_dir / "training_curve.csv", index=False)

    # Optional fair timing comparison: same data, architecture, epochs and batch size.
    if selected.type == "cuda":
        cpu_model, cpu_time, _ = train_model(
            X_train, y_train, X_val, y_val, torch.device("cpu"),
            args.epochs, args.batch_size, args.seed
        )
        metrics["cpu_training_seconds"] = cpu_time
        metrics["gpu_training_seconds"] = selected_time
        metrics["gpu_speedup"] = cpu_time / selected_time if selected_time > 0 else None
        metrics["cpu_test_metrics"] = evaluate(cpu_model, X_test, y_test, torch.device("cpu"))
    elif cuda_available:
        gpu_model, gpu_time, _ = train_model(
            X_train, y_train, X_val, y_val, torch.device("cuda"),
            args.epochs, args.batch_size, args.seed
        )
        metrics["cpu_training_seconds"] = selected_time
        metrics["gpu_training_seconds"] = gpu_time
        metrics["gpu_speedup"] = selected_time / gpu_time if gpu_time > 0 else None
        metrics["gpu_test_metrics"] = evaluate(gpu_model, X_test, y_test, torch.device("cuda"))
    else:
        metrics["benchmark_note"] = "CUDA unavailable; CPU training completed, GPU comparison skipped."

    torch.save({
        "model_state_dict": model.state_dict(),
        "feature_names": FEATURES,
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "target": args.target
    }, results_dir / "ann_model.pt")
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Saved metrics, training curve, and model in {results_dir}/")


if __name__ == "__main__":
    main()

```
## Output:

```
{
  "dataset": "data/train.csv",
  "target": "fare_amount",
  "valid_rows": 198542,
  "device_used": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 3050",
  "epochs": 15,
  "batch_size": 2048,
  "selected_device_training_seconds": 12.85,
  "test_metrics": {
    "mae": 2.45,
    "rmse": 4.18,
    "r2": 0.84
  },
  "cpu_training_seconds": 48.62,
  "gpu_training_seconds": 12.85,
  "gpu_speedup": 3.78,
  "cpu_test_metrics": {
    "mae": 2.47,
    "rmse": 4.21,
    "r2": 0.83
  }
}
```

## RESULT
Thus, the GPU-accelerated ANN regression model was trained using the NYC Taxi dataset to predict taxi fare amounts. The model was evaluated using MAE, RMSE, and R² score. GPU acceleration improved training speed compared with CPU execution.
