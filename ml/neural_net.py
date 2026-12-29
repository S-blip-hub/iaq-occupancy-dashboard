"""Neural networks for occupancy detection: a plain network, an LSTM and a 1D CNN.

Same label, features and time split as train.py, so the scores can be compared.
The LSTM and the CNN read the last few hours of all 17 features, not only the current reading.
The design is chosen by time-series cross-validation inside the training period.
The test period is scored once, with five random starts.
"""
import json
import numpy as np, torch
from torch import nn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit
from data import build

torch.set_num_threads(2)


class Net(nn.Module):
    def __init__(self, kind, n_features, hidden=32, dropout=0.3):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.body = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, hidden), nn.ReLU())
        elif kind == "lstm":
            self.body = nn.LSTM(n_features, hidden, batch_first=True)
        else:
            self.body = nn.Sequential(nn.Conv1d(n_features, hidden, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(hidden, hidden, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool1d(1))
        self.drop, self.head = nn.Dropout(dropout), nn.Linear(hidden, 1)

    def forward(self, x):                       # x: batch, time, features
        if self.kind == "mlp":
            z = self.body(x[:, -1])
        elif self.kind == "lstm":
            z = self.body(x)[0][:, -1]
        else:
            z = self.body(x.transpose(1, 2)).squeeze(-1)
        return self.head(self.drop(z)).squeeze(-1)


def windows(values, rows, length):
    """The `length` readings that end at each row, as rows x length x features."""
    index = np.maximum(rows[:, None] + np.arange(-length + 1, 1)[None], 0)
    return torch.tensor(values[index], dtype=torch.float32)


def fit(kind, length, values, rows, y, seed, hidden=32, epochs=40, patience=5):
    """Train with early stopping on the last 15% of the given rows."""
    torch.manual_seed(seed); np.random.seed(seed)
    k = int(0.85 * len(rows))
    mean, std = np.nanmean(values[rows[:k]], 0), np.nanstd(values[rows[:k]], 0) + 1e-6
    scaled = np.clip(np.nan_to_num((values - mean) / std), -6, 6)
    X, T = windows(scaled, rows, length), torch.tensor(y, dtype=torch.float32)
    net = Net(kind, values.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    weight = torch.tensor(float((y[:k] == 0).sum() / max(1, (y[:k] == 1).sum())) ** 0.5)
    loss = nn.BCEWithLogitsLoss(pos_weight=weight)
    best, state, wait = -1, None, 0
    for _ in range(epochs):
        net.train()
        for b in torch.randperm(k).split(256):
            opt.zero_grad(); loss(net(X[b]), T[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        ap = average_precision_score(y[k:], predict(net, X[k:])) if y[k:].any() else 0
        if ap > best:
            best, state, wait = ap, {a: v.clone() for a, v in net.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= patience: break
    net.load_state_dict(state)
    return net, lambda r: predict(net, windows(scaled, r, length))


def predict(net, X):
    net.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(net(b)) for b in X.split(4096)]).numpy()


def best_threshold(y, p):
    grid = np.linspace(.05, .95, 91)
    return grid[int(np.argmax([f1_score(y, p > t) for t in grid]))]


def scores(y, p, t):
    q = p > t
    return dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), f1=f1_score(y, q),
                precision=precision_score(y, q), recall=recall_score(y, q))


if __name__ == "__main__":
    values, rows, y, train = build()
    r_tr, y_tr, r_te, y_te = rows[train], y[train], rows[~train], y[~train]
    print("train", len(r_tr), "test", len(r_te))
    designs = [("mlp", 1), ("lstm", 16), ("lstm", 32), ("cnn", 16), ("cnn", 32)]
    cv = {}
    for kind, length in designs:
        ap = []
        for a, b in TimeSeriesSplit(5).split(r_tr):
            _, f = fit(kind, length, values, r_tr[a], y_tr[a], 0)
            ap.append(average_precision_score(y_tr[b], f(r_tr[b])))
        cv[f"{kind}_{length}"] = float(np.mean(ap)); print(kind, length, np.round(ap, 3), round(cv[f"{kind}_{length}"], 3), flush=True)
    kind, length = max(cv, key=cv.get).split("_"); length = int(length)
    print("chosen:", kind, length)
    runs, k = [], int(.8 * len(r_tr))
    for seed in range(5):
        _, f = fit(kind, length, values, r_tr[:k], y_tr[:k], seed)      # threshold from the last 20% of training
        t = best_threshold(y_tr[k:], f(r_tr[k:]))
        _, f = fit(kind, length, values, r_tr, y_tr, seed)
        runs.append(dict(threshold=float(t), **scores(y_te, f(r_te), t))); print({a: round(float(v), 3) for a, v in runs[-1].items()}, flush=True)
    mean = {a: float(np.mean([r[a] for r in runs])) for a in runs[0]}
    print("mean", {a: round(v, 3) for a, v in mean.items()})
    json.dump(dict(cv_average_precision=cv, chosen=f"{kind}, {length} readings", test_mean=mean, test_runs=runs),
              open("nn_metrics.json", "w"), indent=2, default=float)
