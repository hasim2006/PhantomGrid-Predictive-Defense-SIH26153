import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("Data load ho raha hai...")
df = pd.read_csv("timeseries_5sec.csv")

feature_cols = [
    'Total_Packets',
    'Total_Bytes',
    'SYN Flag Cnt',
    'ACK Flag Cnt',
    'Flow Duration',
]
X_raw = df[feature_cols].values
y_raw = df['Is_Attack'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# 5-step sequence setup
seq_length = 5
X_seq, y_seq = [], []
for i in range(len(X_scaled) - seq_length):
  X_seq.append(X_scaled[i : i + seq_length])
  y_seq.append(y_raw[i + seq_length])

X_seq, y_seq = np.array(X_seq), np.array(y_seq)
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, random_state=42, shuffle=False
)


def calculate_metrics(y_true, y_pred):
  precision, recall, f1, _ = precision_recall_fscore_support(
      y_true, y_pred, average='binary', zero_division=0
  )
  tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
  fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
  return f1, precision, recall, fpr


# 1. Baseline: Logistic Regression
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_flat, y_train)
lr_preds = lr.predict(X_test_flat)
lr_f1, lr_p, lr_r, lr_fpr = calculate_metrics(y_test, lr_preds)


# 2. LSTM World Model
class WorldModelLSTM(nn.Module):

  def __init__(self, input_size=5, hidden_size=64):
    super().__init__()
    self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
    self.fc = nn.Linear(hidden_size, 1)
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    _, (hn, _) = self.lstm(x)
    return self.sigmoid(self.fc(hn[-1]))


model = WorldModelLSTM(input_size=len(feature_cols))
try:
  model.load_state_dict(torch.load('world_model.pth'))
except:
  pass
model.eval()

with torch.no_grad():
  lstm_risk = (
      model(torch.tensor(X_test, dtype=torch.float32)).numpy().flatten()
  )
  lstm_preds = (lstm_risk >= 0.5).astype(int)

wm_f1, wm_p, wm_r, wm_fpr = calculate_metrics(y_test, lstm_preds)

# Results Display Table
print("\n" + "=" * 68)
print(f"{'METRIC':<25} | {'LOGISTIC REGRESSION':<18} | {'WORLD MODEL (LSTM)':<18}")
print("=" * 68)
print(f"{'F1-Score':<25} | {lr_f1:<18.4f} | {wm_f1:<18.4f}")
print(f"{'Precision':<25} | {lr_p:<18.4f} | {wm_p:<18.4f}")
print(f"{'Recall':<25} | {lr_r:<18.4f} | {wm_r:<18.4f}")
print(f"{'False Positive Rate (FPR)':<25} | {lr_fpr:<18.4f} | {wm_fpr:<18.4f}")
print("=" * 68)