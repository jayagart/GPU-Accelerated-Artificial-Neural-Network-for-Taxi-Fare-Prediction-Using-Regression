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
