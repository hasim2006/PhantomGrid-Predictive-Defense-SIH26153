import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Day 2 ka generated data load karein
print("Data load kiya ja raha hai...")
df = pd.read_csv("timeseries_5sec.csv")

# Feature selection
feature_cols = ['Total_Packets', 'Total_Bytes', 'SYN Flag Cnt', 'ACK Flag Cnt', 'Flow Duration']
X_raw = df[feature_cols].values
y_raw = df['Is_Attack'].values

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# 2. Sequence data banana: Pichhle 5 steps (t-4 se t) -> Next step target (t+1)
seq_length = 5
X_seq, y_seq = [], []

for i in range(len(X_scaled) - seq_length):
    X_seq.append(X_scaled[i : i + seq_length])
    y_seq.append(y_raw[i + seq_length])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, random_state=42, shuffle=False
)

# -------------------------------------------------------------
# Baseline 1: Standard Logistic Regression
# -------------------------------------------------------------
print("\n--- Training Logistic Regression (Baseline) ---")
# 3D sequence ko flat 2D me convert karein baseline ke liye
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_flat, y_train)
lr_preds = lr_model.predict(X_test_flat)
lr_f1 = f1_score(y_test, lr_preds, zero_division=0)
print(f"Logistic Regression F1-Score: {lr_f1:.4f}")

# -------------------------------------------------------------
# AI Brain: PyTorch LSTM World Model
# -------------------------------------------------------------
print("\n--- Training PyTorch LSTM World Model ---")


class WorldModelLSTM(nn.Module):

  def __init__(self, input_size, hidden_size=64):
    super().__init__()
    self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
    self.fc = nn.Linear(hidden_size, 1)
    self.sigmoid = nn.Sigmoid()

  def forward(self, x):
    _, (hn, _) = self.lstm(x)
    out = self.fc(hn[-1])
    risk_score = self.sigmoid(out)
    return risk_score


# Tensors me convert karein
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

model = WorldModelLSTM(input_size=len(feature_cols))
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

# Train loop (20 Epochs)
epochs = 20
for epoch in range(1, epochs + 1):
  model.train()
  optimizer.zero_grad()
  outputs = model(X_train_t)
  loss = criterion(outputs, y_train_t)
  loss.backward()
  optimizer.step()

  if epoch % 5 == 0 or epoch == 1:
    print(f"Epoch [{epoch}/{epochs}] - Loss: {loss.item():.4f}")

# Model Evaluation & Risk Scores
model.eval()
with torch.no_grad():
  risk_scores = model(X_test_t).numpy()
  lstm_preds = (risk_scores >= 0.5).astype(int).flatten()

lstm_f1 = f1_score(y_test, lstm_preds, zero_division=0)

# -------------------------------------------------------------
# Final Comparison & Saving Models
# -------------------------------------------------------------
print("\n" + "=" * 45)
print("             MODEL COMPARISON RESULTS        ")
print("=" * 45)
print(f"Logistic Regression F1-Score : {lr_f1:.4f}")
print(f"LSTM World Model F1-Score    : {lstm_f1:.4f}")
print("=" * 45)

# Example risk score preview for sample time steps
print("\nSample Next-Step Attack Risk Predictions:")
for i in range(min(5, len(risk_scores))):
  score = risk_scores[i][0] * 100
  print(
      f"Time t+{i+1} -> Risk: {score:5.2f}% | Actual:"
      f" {'ATTACK' if y_test[i]==1 else 'BENIGN'}"
  )

# Model save karein future use ke liye
torch.save(model.state_dict(), "world_model.pth")
print("\nModel saved successfully as 'world_model.pth'!")