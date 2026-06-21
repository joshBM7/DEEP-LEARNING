"""
Partie III – RNN, LSTM, GRU et Seq2Seq
Tâche : modèle de langage caractère + mini Seq2Seq (prédiction de séquences inversées)
"""

import torch
import torch.nn as nn
import numpy as np
import math
import json
from sklearn.datasets import fetch_20newsgroups

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────── 1. Corpus réel ───────────────
print("Chargement du corpus 20 Newsgroups...")
newsgroups = fetch_20newsgroups(subset="train", remove=("headers", "footers", "quotes"))
texts = newsgroups.data[:800]
corpus = "\n".join(texts)
corpus = "".join(c for c in corpus if c.isprintable())

chars = sorted(set(corpus))
vocab_size = len(chars)
char2idx = {c: i for i, c in enumerate(chars)}
idx2char = {i: c for c, i in char2idx.items()}

encoded = torch.tensor([char2idx[c] for c in corpus], dtype=torch.long)

# Préparer les séquences
SEQ_LEN = 40

def make_sequences(data, seq_len):
    X, Y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        Y.append(data[i+1:i+seq_len+1])
    return torch.stack(X), torch.stack(Y)

X_seq, Y_seq = make_sequences(encoded, SEQ_LEN)
X_seq, Y_seq = X_seq.to(device), Y_seq.to(device)
n = len(X_seq)
split = int(n * 0.8)
Xt_s, yt_s = X_seq[:split], Y_seq[:split]
Xv_s, yv_s = X_seq[split:], Y_seq[split:]

# ─────────────── 2. Modèles de langage (RNN / LSTM / GRU) ───────────────
class CharLM(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, hidden_dim=128, n_layers=1, model_type="lstm"):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.model_type = model_type.lower()
        if self.model_type == "rnn":
            self.rnn = nn.RNN(emb_dim, hidden_dim, n_layers, batch_first=True)
        elif self.model_type == "lstm":
            self.rnn = nn.LSTM(emb_dim, hidden_dim, n_layers, batch_first=True)
        elif self.model_type == "gru":
            self.rnn = nn.GRU(emb_dim, hidden_dim, n_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        e = self.emb(x)
        out, hidden = self.rnn(e, hidden)
        logits = self.fc(out)
        return logits, hidden

    def init_hidden(self, batch_size):
        h = torch.zeros(self.n_layers, batch_size, self.hidden_dim).to(device)
        if self.model_type == "lstm":
            return (h, torch.zeros_like(h))
        return h

def compute_perplexity(model, X, Y, batch_size=32):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0
    count = 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb, yb = X[i:i+batch_size], Y[i:i+batch_size]
            logits, _ = model(xb)
            loss = criterion(logits.reshape(-1, vocab_size), yb.reshape(-1))
            total_loss += loss.item()
            count += 1
    return math.exp(total_loss / count) if count > 0 else float("inf")

def train_lm(model, Xt, yt, Xv, yv, epochs=30, lr=1e-3, batch_size=32, clip=1.0):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    n = len(Xt)
    train_losses, perplexities = [], []

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0
        nb = 0
        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            xb, yb = Xt[idx], yt[idx]
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits.reshape(-1, vocab_size), yb.reshape(-1))
            loss.backward()
            # Gradient clipping (BPTT)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            epoch_loss += loss.item()
            nb += 1
        train_losses.append(epoch_loss / nb)
        ppl = compute_perplexity(model, Xv, yv)
        perplexities.append(ppl)

    return train_losses, perplexities

lm_results = {}
for mtype in ["rnn", "lstm", "gru"]:
    print(f"Entraînement {mtype.upper()}...")
    m = CharLM(vocab_size, model_type=mtype).to(device)
    tl, ppls = train_lm(m, Xt_s, yt_s, Xv_s, yv_s, epochs=30)
    lm_results[mtype] = {
        "final_train_loss": tl[-1],
        "final_val_perplexity": ppls[-1],
        "perplexity_curve": ppls
    }
    print(f"  {mtype.upper()} | Train Loss={tl[-1]:.4f} | Val Perplexity={ppls[-1]:.2f}")

# ─────────────── 3. Seq2Seq (inversion de séquences de chiffres) ───────────────
# Tâche simple : inverser une séquence de longueur 10 (0-9)
SOS, EOS = 10, 11
SEQ2SEQ_VOCAB = 12  # 0-9 + SOS + EOS

def make_seq2seq_data(n=1000, seq_len=8):
    src, tgt = [], []
    for _ in range(n):
        s = torch.randint(0, 10, (seq_len,))
        t = torch.flip(s, [0])
        src.append(s)
        tgt.append(t)
    return torch.stack(src), torch.stack(tgt)

src_data, tgt_data = make_seq2seq_data(1000, 8)
src_data, tgt_data = src_data.to(device), tgt_data.to(device)
split2 = 800
src_tr, tgt_tr = src_data[:split2], tgt_data[:split2]
src_te, tgt_te = src_data[split2:], tgt_data[split2:]

class Encoder(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
    def forward(self, x):
        return self.lstm(self.emb(x))

class Decoder(nn.Module):
    def __init__(self, vocab, emb, hid):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hid, batch_first=True)
        self.fc = nn.Linear(hid, vocab)
    def forward(self, x, h, c):
        out, (h, c) = self.lstm(self.emb(x.unsqueeze(1)), (h, c))
        return self.fc(out.squeeze(1)), h, c

class Seq2Seq(nn.Module):
    def __init__(self, enc, dec):
        super().__init__()
        self.enc = enc
        self.dec = dec
    def forward(self, src, tgt, teacher_forcing=0.5):
        _, (h, c) = self.enc(src)
        batch = src.shape[0]
        tgt_len = tgt.shape[1]
        inp = torch.full((batch,), SOS, dtype=torch.long, device=device)
        outputs = []
        for t in range(tgt_len):
            out, h, c = self.dec(inp, h, c)
            outputs.append(out.unsqueeze(1))
            use_tf = (np.random.random() < teacher_forcing)
            inp = tgt[:, t] if use_tf else out.argmax(1)
        return torch.cat(outputs, dim=1)

enc = Encoder(SEQ2SEQ_VOCAB, 32, 64).to(device)
dec = Decoder(SEQ2SEQ_VOCAB, 32, 64).to(device)
seq2seq = Seq2Seq(enc, dec).to(device)

criterion = nn.CrossEntropyLoss()
opt = torch.optim.Adam(seq2seq.parameters(), lr=1e-3)

s2s_losses = []
for epoch in range(50):
    seq2seq.train()
    perm = torch.randperm(split2)
    epoch_loss = 0
    for i in range(0, split2, 32):
        idx = perm[i:i+32]
        xb, yb = src_tr[idx], tgt_tr[idx]
        opt.zero_grad()
        out = seq2seq(xb, yb, teacher_forcing=0.5)
        loss = criterion(out.reshape(-1, SEQ2SEQ_VOCAB), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(seq2seq.parameters(), 1.0)
        opt.step()
        epoch_loss += loss.item()
    s2s_losses.append(epoch_loss / (split2 // 32))

# ─────────────── 4. Décodage glouton vs Beam search ───────────────
def greedy_decode(model, src, max_len=8):
    model.eval()
    with torch.no_grad():
        _, (h, c) = model.enc(src.unsqueeze(0))
        inp = torch.tensor([SOS], device=device)
        result = []
        for _ in range(max_len):
            out, h, c = model.dec(inp, h, c)
            tok = out.argmax(1)
            result.append(tok.item())
            inp = tok
        return result

def beam_search(model, src, beam_width=3, max_len=8):
    model.eval()
    with torch.no_grad():
        _, (h, c) = model.enc(src.unsqueeze(0))
        beams = [(0.0, [SOS], h, c)]
        completed = []
        for _ in range(max_len):
            new_beams = []
            for score, seq, h_b, c_b in beams:
                inp = torch.tensor([seq[-1]], device=device)
                out, nh, nc = model.dec(inp, h_b, c_b)
                log_probs = torch.log_softmax(out, dim=-1).squeeze(0)
                top_probs, top_ids = log_probs.topk(beam_width)
                for prob, tok in zip(top_probs.tolist(), top_ids.tolist()):
                    new_score = score + prob
                    new_seq = seq + [tok]
                    if tok == EOS:
                        completed.append((new_score, new_seq[1:]))
                    else:
                        new_beams.append((new_score, new_seq, nh.clone(), nc.clone()))
            beams = sorted(new_beams, key=lambda x: x[0], reverse=True)[:beam_width]
            if not beams: break
        if completed:
            return max(completed, key=lambda x: x[0])[1]
        return beams[0][1][1:] if beams else []

# Évaluation sur test set
correct_greedy, correct_beam = 0, 0
for i in range(len(src_te)):
    s = src_te[i]
    t = tgt_te[i].tolist()
    g = greedy_decode(seq2seq, s)
    b = beam_search(seq2seq, s)
    if g == t: correct_greedy += 1
    if b == t: correct_beam += 1

acc_greedy = correct_greedy / len(src_te)
acc_beam = correct_beam / len(src_te)
print(f"\nSeq2Seq Greedy Acc = {acc_greedy:.4f} | Beam Acc = {acc_beam:.4f}")

seq2seq_results = {
    "greedy_acc": acc_greedy,
    "beam_acc": acc_beam,
    "final_s2s_loss": s2s_losses[-1],
    "lm_comparison": lm_results
}

with open("part3_results.json", "w") as f:
    json.dump(seq2seq_results, f, indent=2)

print("Part III done.")
