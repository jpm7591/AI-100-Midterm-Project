"""
Midterm Project – AI 100
Deep Learning: Capacity Shortage Prediction
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ── 1. Dataset ──────────────────────────────────────────────────────────────
# Each row = one market segment observation (simulated multi-year data)
# Features: industry_sales, growth_rate, market_share, units_next_year,
#           low_end_units, high_end_units, units_needed
# Label: 1 = capacity shortage (units_needed > units_next_year), 0 = no shortage

np.random.seed(42)

# Base data from the project brief (5 segments × 1 year = seed rows)
base = {
    "segment":        ["trad","low_end","high_end","performance","size"],
    "industry_sales": [11399, 16200, 6087, 5652, 5360],
    "growth_rate":    [0.092, 0.117,  0.162, 0.198, 0.183],
    "market_share":   [0.543, 0.574,  0.781, 0.642, 0.697],
    "units_next_year":[6762,  10395,  5523,  4348,  4421],
    "low_end_units":  [7438,  11435,  6075,  4783,  4863],
    "high_end_units": [8790,  13514,  7180,  5652,  5748],
    "units_needed":   [8790,  13514,  7180,  5652,  5748],
}
base_df = pd.DataFrame(base)

# Simulate 200 observations by adding realistic noise
rows = []
for _ in range(200):
    for _, r in base_df.iterrows():
        noise = np.random.normal(1.0, 0.15)  # ±15% variation
        ind   = r["industry_sales"] * noise
        gr    = max(0.01, r["growth_rate"]  + np.random.normal(0, 0.03))
        ms    = min(1.0,  r["market_share"] + np.random.normal(0, 0.05))
        uny   = r["units_next_year"] * noise
        le    = r["low_end_units"]   * noise
        he    = r["high_end_units"]  * noise
        un    = r["units_needed"]    * np.random.normal(1.0, 0.20)
        shortage = 1 if un > uny else 0
        rows.append([ind, gr, ms, uny, le, he, un, shortage])

df = pd.DataFrame(rows, columns=[
    "industry_sales","growth_rate","market_share",
    "units_next_year","low_end_units","high_end_units",
    "units_needed","shortage"
])

print(f"Dataset shape: {df.shape}")
print(f"Shortage rate: {df['shortage'].mean():.1%}\n")

# ── 2. Preprocessing ─────────────────────────────────────────────────────────
X = df.drop("shortage", axis=1).values
y = df["shortage"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

# ── 3. Deep Learning Model (NumPy MLP — no heavy framework needed) ───────────
def sigmoid(z):      return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def relu(z):         return np.maximum(0, z)
def relu_back(z):    return (z > 0).astype(float)
def bce(y, yhat):    yhat = np.clip(yhat, 1e-9, 1-1e-9); return -np.mean(y*np.log(yhat)+(1-y)*np.log(1-yhat))

class MLP:
    """3-layer neural network: input(7) → 16 → 8 → 1"""
    def __init__(self, lr=0.01):
        self.lr = lr
        rng = np.random.default_rng(0)
        self.W1 = rng.normal(0, 0.1, (7, 16))
        self.b1 = np.zeros(16)
        self.W2 = rng.normal(0, 0.1, (16, 8))
        self.b2 = np.zeros(8)
        self.W3 = rng.normal(0, 0.1, (8, 1))
        self.b3 = np.zeros(1)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1;  self.a1 = relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2; self.a2 = relu(self.z2)
        self.z3 = self.a2 @ self.W3 + self.b3; self.a3 = sigmoid(self.z3)
        return self.a3.flatten()

    def backward(self, X, y):
        m = X.shape[0]
        yhat = self.a3.flatten()
        dz3  = (yhat - y).reshape(-1, 1) / m
        dW3  = self.a2.T @ dz3
        db3  = dz3.sum(0)
        da2  = dz3 @ self.W3.T
        dz2  = da2 * relu_back(self.z2)
        dW2  = self.a1.T @ dz2
        db2  = dz2.sum(0)
        da1  = dz2 @ self.W2.T
        dz1  = da1 * relu_back(self.z1)
        dW1  = X.T @ dz1
        db1  = dz1.sum(0)
        self.W3 -= self.lr * dW3; self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2; self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1; self.b1 -= self.lr * db1

    def train(self, X, y, epochs=300, batch=32):
        losses = []
        for ep in range(epochs):
            idx = np.random.permutation(X.shape[0])
            for i in range(0, X.shape[0], batch):
                Xb = X[idx[i:i+batch]]; yb = y[idx[i:i+batch]]
                self.forward(Xb); self.backward(Xb, yb)
            yhat = self.forward(X)
            losses.append(bce(y, yhat))
            if ep % 50 == 0:
                print(f"  Epoch {ep:3d}  Loss: {losses[-1]:.4f}")
        return losses

    def predict(self, X, threshold=0.5):
        return (self.forward(X) >= threshold).astype(int)

# ── 4. Train ──────────────────────────────────────────────────────────────────
print("Training MLP...")
model = MLP(lr=0.005)
losses = model.train(X_train, y_train, epochs=300)

# ── 5. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc:.1%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Shortage","Shortage"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save results for report
results = {
    "accuracy": acc,
    "losses": losses,
    "y_test": y_test,
    "y_pred": y_pred,
    "cm": confusion_matrix(y_test, y_pred),
    "report": classification_report(y_test, y_pred, target_names=["No Shortage","Shortage"])
}
np.save("/home/claude/results.npy", results, allow_pickle=True)
print("\nDone. Results saved.")
