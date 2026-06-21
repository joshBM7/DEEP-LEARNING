"""
Partie I – MLP et ingénierie PyTorch
Dataset : Breast Cancer Wisconsin
"""

import torch
import torch.nn as nn
import numpy as np
import json
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ─────────────── 1. Données ───────────────
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def to_tensor(X, y):
    return torch.tensor(X, dtype=torch.float32).to(device), torch.tensor(y, dtype=torch.long).to(device)

Xt, yt = to_tensor(X_train, y_train)
Xv, yv = to_tensor(X_val, y_val)
Xts, yts = to_tensor(X_test, y_test)

# ─────────────── 2. MLP version nn.Sequential ───────────────
mlp_seq = nn.Sequential(
    nn.Linear(30, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(32, 2)
).to(device)

# ─────────────── 3. MLP version classe personnalisée ───────────────
class MLP(nn.Module):
    def __init__(self, input_dim=30, hidden_dims=[64, 32], n_classes=2, dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

mlp_custom = MLP().to(device)

# ─────────────── 4. Initialisation ───────────────
def init_weights(model, method="xavier"):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if method == "xavier":
                nn.init.xavier_uniform_(m.weight)
            elif method == "gaussian":
                nn.init.normal_(m.weight, mean=0, std=0.01)
            elif method == "constant":
                nn.init.constant_(m.weight, 0.01)
            nn.init.zeros_(m.bias)

# ─────────────── 5. Entraînement ───────────────
def train_model(model, Xt, yt, Xv, yv, epochs=100, lr=1e-3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_val_acc = 0
    best_state = None
    train_losses, val_accs = [], []

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(Xt)
        loss = criterion(out, yt)
        loss.backward()
        optimizer.step()
        train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            pred = model(Xv).argmax(1)
            val_acc = (pred == yv).float().mean().item()
            val_accs.append(val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return train_losses, val_accs, best_val_acc

results = {}
for init_method in ["xavier", "gaussian", "constant"]:
    model = MLP().to(device)
    init_weights(model, init_method)
    losses, val_accs, best_acc = train_model(model, Xt, yt, Xv, yv)
    results[init_method] = {"best_val_acc": best_acc, "final_losses": losses[-10:]}
    print(f"Init={init_method:10s} | Best Val Acc = {best_acc:.4f}")

# Sauvegarder le meilleur modèle (xavier)
best_model = MLP().to(device)
init_weights(best_model, "xavier")
train_model(best_model, Xt, yt, Xv, yv, epochs=150)
torch.save(best_model.state_dict(), "best_mlp.pt")

# Rechargement
loaded = MLP().to(device)
loaded.load_state_dict(torch.load("best_mlp.pt", map_location=device))
loaded.eval()

# ─────────────── 6. Évaluation finale ───────────────
with torch.no_grad():
    pred_test = loaded(Xts).argmax(1).cpu().numpy()
y_test_np = yts.cpu().numpy()

acc = accuracy_score(y_test_np, pred_test)
prec = precision_score(y_test_np, pred_test)
rec = recall_score(y_test_np, pred_test)
f1 = f1_score(y_test_np, pred_test)
cm = confusion_matrix(y_test_np, pred_test)

metrics = {
    "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
    "confusion_matrix": cm.tolist(), "init_comparison": results
}
print(f"\nTest Accuracy={acc:.4f} | Precision={prec:.4f} | Recall={rec:.4f} | F1={f1:.4f}")
print(f"Confusion Matrix:\n{cm}")

with open("part1_results.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Part I done.")
