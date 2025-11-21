🧠 Equitable Spatio-Temporal Modeling for Crisis Prediction
📘 Overview

This project implements a CNN-LSTM based model for equitable crisis prediction using spatio-temporal features.
The goal is to predict regional crisis severity (e.g., healthcare, environmental, or socio-economic) while ensuring fairness across population groups using a soft False Negative Rate (FNR) fairness constraint.

⚙️ Project Structure :
```text
Chennai-Project/
├── data/
│   ├── census_tracts.zip       # Input census data
│   ├── sdoh.csv                # Social determinants of health data
│   ├── panel.parquet           # Combined dataset (generated via script)
│   └── air/
│       ├── no2.csv
│       ├── o3.csv
│       └── pm25.csv
├── src/
│   ├── data_prep.py            # Builds the panel.parquet file
│   ├── model.py                # CNN-LSTM architecture + fairness loss
│   ├── train.py                # Model training script
│   └── test.py                 # Evaluation script
├── models/
│   ├── cnn_lstm_checkpoint.pt  # Saved model weights (after training)
│   └── scaler_static.pkl       # Scaler for static features
└── README.md


🧩 1. Environment Setup

Install required dependencies:

pip install -r requirements.txt


If you don’t have a requirements.txt, you can use:

pip install torch numpy pandas pyarrow scikit-learn joblib tqdm matplotlib


🧰 2. Data Preparation

Since data/panel.parquet (≈180 MB) is not uploaded to GitHub, you’ll need to recreate it locally.

Run the following command from the project root:

python src/data_prep.py \
  --census_zip "data/census_tracts.zip" \
  --no2 "data/air/no2.csv" \
  --o3 "data/air/o3.csv" \
  --pm25 "data/air/pm25.csv" \
  --sdoh "data/sdoh.csv" \
  --output "data/panel.parquet"

This script merges and preprocesses all datasets into a unified spatio-temporal panel.


🧠 3. Model Training

Once panel.parquet is ready, train the model:

python src/train.py \
  --panel "data/panel.parquet" \
  --seq_len 14 \
  --batch_size 128 \
  --epochs 30 \
  --lr 0.001 \
  --checkpoint "models/cnn_lstm_checkpoint.pt" \
  --scaler_out "models/scaler_static.pkl" \
  --cnn_channels 32 \
  --lstm_hidden 64 \
  --lambda_fair 10.0 \
  --tau 1.0 \
  --crisis_percentile 90.0


  📝 Notes

1. Training may take time depending on your hardware.

2. The model automatically saves checkpoints (you can stop mid-way and still use the last saved model).

   🔍 4. Model Evaluation / Testing

After training, evaluate the model performance:

python src/test.py \
  --panel "data/panel.parquet" \
  --checkpoint "models/cnn_lstm_checkpoint.pt" \
  --scaler_in "models/scaler_static.pkl" \
  --seq_len 14 \
  --batch_size 128 \
  --crisis_percentile 90.0


This script will:

Load the trained model

Compute accuracy metrics

Report fairness variance across groups

📊 5. Outputs

After training and testing, you’ll get:

models/cnn_lstm_checkpoint.pt → trained model weights

models/scaler_static.pkl → scaler for static features

Training logs and fairness metrics printed to console


⚖️ 6. Fairness Objective

The model minimizes a combined loss:

Total Loss = MSE + 𝜆fair × Var(Soft-FNR)

This ensures prediction accuracy while maintaining equitable performance across demographic or spatial groups.




