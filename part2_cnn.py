"""
Partie II – CNN et vision par ordinateur
Dataset : MNIST (via torchvision)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torchvision import datasets, transforms

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────── 1. Données MNIST (vision par ordinateur) ───────────────
print("Chargement MNIST dataset...")
transform = transforms.Compose([transforms.ToTensor()])
train_dataset = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root="data", train=False, download=True, transform=transform)

X_train = np.stack([img.numpy().squeeze(0) for img, _ in train_dataset]).astype(np.float32)
y_train = np.array([label for _, label in train_dataset], dtype=np.int64)
X_test = np.stack([img.numpy().squeeze(0) for img, _ in test_dataset]).astype(np.float32)
y_test = np.array([label for _, label in test_dataset], dtype=np.int64)

X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.10, random_state=42, stratify=y_train)
X_tr, X_te, y_tr, y_te = train_test_split(X_tr, y_tr, test_size=0.10, random_state=42, stratify=y_tr)

def to_cnn_tensor(X, y):
    return (torch.tensor(X.reshape(-1,1,8,8)).to(device),
            torch.tensor(y, dtype=torch.long).to(device))

Xt_c, yt_c = to_cnn_tensor(X_tr, y_tr)
Xv_c, yv_c = to_cnn_tensor(X_val, y_val)
Xts_c, yts_c = to_cnn_tensor(X_te, y_te)

# ─────────────── 2. Corrélation croisée 2D manuelle ───────────────
def cross_correlate_2d(x, kernel):
    """Corrélation croisée 2D sans padding."""
    kh, kw = kernel.shape
    oh = x.shape[0] - kh + 1
    ow = x.shape[1] - kw + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = (x[i:i+kh, j:j+kw] * kernel).sum()
    return out

def max_pool_manual(x, pool=2):
    oh = x.shape[0] // pool
    ow = x.shape[1] // pool
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = x[i*pool:(i+1)*pool, j*pool:(j+1)*pool].max()
    return out

def avg_pool_manual(x, pool=2):
    oh = x.shape[0] // pool
    ow = x.shape[1] // pool
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = x[i*pool:(i+1)*pool, j*pool:(j+1)*pool].mean()
    return out

def conv_output_size(n, f, p, s):
    return (n - f + 2*p) // s + 1

# Calculs dimensionnels pour images 8x8
calc = {
    "input_8x8_conv3x3_pad0_stride1": conv_output_size(8, 3, 0, 1),   # =6
    "input_8x8_conv3x3_pad1_stride1": conv_output_size(8, 3, 1, 1),   # =8
    "after_maxpool2x2_from_6": conv_output_size(6, 2, 0, 2),           # =3
}
print("Calculs dimensionnels (8x8):", calc)

# ─────────────── 3. CNN adapté aux images MNIST 28x28 ───────────────
class LeNetDigits(nn.Module):
    """
    Adapté aux images 28×28 du dataset MNIST.
    Architecture :
      conv1(1→8, 3×3, pad=1) → 28×28 → MaxPool(2) → 14×14
      conv2(8→16, 3×3, pad=1) → 14×14
      FC: 16*14*14=3136 → 64 → 32 → 10
    """
    def __init__(self, n_filters1=8, n_filters2=16, pool_type="max", use_conv1x1=False):
        super().__init__()
        self.pool_type = pool_type
        self.conv1 = nn.Conv2d(1, n_filters1, 3, padding=1)  # 28→28
        self.conv1x1 = nn.Conv2d(n_filters1, n_filters1, 1) if use_conv1x1 else None
        self.conv2 = nn.Conv2d(n_filters1, n_filters2, 3, padding=1)  # 14→14
        if pool_type == "max":
            self.pool = nn.MaxPool2d(2, 2)
        else:
            self.pool = nn.AvgPool2d(2, 2)
        self.fc1 = nn.Linear(n_filters2 * 14 * 14, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 10)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28→14
        if self.conv1x1:
            x = F.relu(self.conv1x1(x))
        x = F.relu(self.conv2(x))              # 14→14
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# MLP simple pour comparaison (784 pixels)
class MLPImage(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 10)
        )
    def forward(self, x): return self.net(x)

# ─────────────── 4. Entraînement ───────────────
def train_cnn(model, Xt, yt, Xv, yv, epochs=10, lr=1e-3, batch_size=128):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n = Xt.shape[0]
    train_losses, val_accs = [], []
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            xb, yb = Xt[idx], yt[idx]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        train_losses.append(epoch_loss / (n // batch_size))

        model.eval()
        with torch.no_grad():
            pred = model(Xv).argmax(1)
            val_acc = (pred == yv).float().mean().item()
            val_accs.append(val_acc)
    return train_losses, val_accs

cnn_results = {}

# Architecture de base (LeNet)
cnn_base = LeNetDigits().to(device)
tl, va = train_cnn(cnn_base, Xt_c, yt_c, Xv_c, yv_c, epochs=30)
cnn_base.eval()
with torch.no_grad():
    pred = cnn_base(Xts_c).argmax(1).cpu().numpy()
acc_cnn = accuracy_score(yts_c.cpu().numpy(), pred)
cnn_results["lenet_base"] = {"val_acc": va[-1], "test_acc": acc_cnn}
print(f"CNN LeNet base     | Test Acc = {acc_cnn:.4f}")

# Avec avg pooling
cnn_avg = LeNetDigits(pool_type="avg").to(device)
tl2, va2 = train_cnn(cnn_avg, Xt_c, yt_c, Xv_c, yv_c, epochs=30)
cnn_avg.eval()
with torch.no_grad():
    pred2 = cnn_avg(Xts_c).argmax(1).cpu().numpy()
acc_avg = accuracy_score(yts_c.cpu().numpy(), pred2)
cnn_results["lenet_avgpool"] = {"val_acc": va2[-1], "test_acc": acc_avg}
print(f"CNN AvgPool        | Test Acc = {acc_avg:.4f}")

# Avec conv 1x1
cnn_1x1 = LeNetDigits(use_conv1x1=True).to(device)
tl3, va3 = train_cnn(cnn_1x1, Xt_c, yt_c, Xv_c, yv_c, epochs=30)
cnn_1x1.eval()
with torch.no_grad():
    pred3 = cnn_1x1(Xts_c).argmax(1).cpu().numpy()
acc_1x1 = accuracy_score(yts_c.cpu().numpy(), pred3)
cnn_results["lenet_conv1x1"] = {"val_acc": va3[-1], "test_acc": acc_1x1}
print(f"CNN + conv1x1      | Test Acc = {acc_1x1:.4f}")

# MLP pour comparaison
mlp_img = MLPImage().to(device)
tl4, va4 = train_cnn(mlp_img, Xt_c, yt_c, Xv_c, yv_c, epochs=30)
mlp_img.eval()
with torch.no_grad():
    pred4 = mlp_img(Xts_c).argmax(1).cpu().numpy()
acc_mlp = accuracy_score(yts_c.cpu().numpy(), pred4)
cnn_results["mlp_image"] = {"val_acc": va4[-1], "test_acc": acc_mlp}
print(f"MLP (image)        | Test Acc = {acc_mlp:.4f}")

with open("part2_results.json", "w") as f:
    json.dump(cnn_results, f, indent=2)

print("Part II done.")
