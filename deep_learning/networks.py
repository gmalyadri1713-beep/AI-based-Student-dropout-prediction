"""ANN and DNN classifiers (PyTorch for training, NumPy for prediction).

Trained weights are kept as NumPy arrays, so a model saved with Joblib loads on
any PC and does not depend on the installed PyTorch version.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

ARCHITECTURES = {
    "ann": ("Artificial Neural Network (ANN)", (32, 16), 0.20),
    "dnn": ("Deep Neural Network (DNN)", (128, 64, 32, 16), 0.30),
}


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


class NeuralNetClassifier(ClassifierMixin, BaseEstimator):
    """Dense -> BatchNorm -> ReLU -> Dropout blocks with a single logit output."""

    def __init__(self, hidden=(32, 16), dropout=0.2, lr=1e-3, epochs=80, batch_size=64,
                 patience=12, weight_decay=1e-3, random_state=42):
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.weight_decay = weight_decay
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        from torch import nn

        torch.manual_seed(self.random_state)
        X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y.astype(np.float32), test_size=0.2, stratify=y, random_state=self.random_state)

        layers, width = [], X.shape[1]
        for units in self.hidden:
            layers += [nn.Linear(width, units), nn.BatchNorm1d(units), nn.ReLU(), nn.Dropout(self.dropout)]
            width = units
        layers.append(nn.Linear(width, 1))
        net = nn.Sequential(*layers)

        pos_weight = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1)], dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimiser = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        Xt, yt = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
        Xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va)

        history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
        best, best_state, waited = np.inf, None, 0
        generator = torch.Generator().manual_seed(self.random_state)
        for epoch in range(self.epochs):
            net.train()
            order = torch.randperm(len(Xt), generator=generator)
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                if len(batch) < 2:
                    continue
                optimiser.zero_grad()
                loss_fn(net(Xt[batch]).squeeze(1), yt[batch]).backward()
                optimiser.step()
            net.eval()
            with torch.no_grad():
                for name, data, target in (("", Xt, yt), ("val_", Xv, yv)):
                    logits = net(data).squeeze(1)
                    history[name + "loss"].append(round(float(loss_fn(logits, target)), 5))
                    history[name + "accuracy"].append(
                        round(float(((logits > 0).float() == target).float().mean()), 5))
            if history["val_loss"][-1] < best - 1e-4:
                best, waited = history["val_loss"][-1], 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
                self.best_epoch_ = epoch + 1
            else:
                waited += 1
                if waited >= self.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.history_ = history
        self.layers_ = self._export(net)
        # Platt calibration on the validation part: undoes the class weighting
        self.calibrator_ = LogisticRegression(C=1e6).fit(self.logits(X_va).reshape(-1, 1), y_va.astype(int))
        return self

    @staticmethod
    def _export(net):
        out = []
        for layer in net:
            kind = type(layer).__name__
            if kind == "Linear":
                out.append(("dense", layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy()))
            elif kind == "BatchNorm1d":
                scale = layer.weight.detach().numpy() / np.sqrt(layer.running_var.numpy() + layer.eps)
                out.append(("norm", scale.copy(),
                            (layer.bias.detach().numpy() - layer.running_mean.numpy() * scale).copy()))
            elif kind == "ReLU":
                out.append(("relu",))
        return out

    def logits(self, X):
        out = np.asarray(X, dtype=np.float32)
        for layer in self.layers_:
            if layer[0] == "dense":
                out = out @ layer[1] + layer[2]
            elif layer[0] == "norm":
                out = out * layer[1] + layer[2]
            else:
                out = np.maximum(out, 0)
        return out[:, 0]

    def predict_proba(self, X):
        z = self.logits(X)
        p = _sigmoid(self.calibrator_.coef_[0, 0] * z + self.calibrator_.intercept_[0])
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


def build_dl_model(key, numeric, categorical):
    from sklearn.pipeline import Pipeline
    from ml.preprocessing import build_preprocessor
    _, hidden, dropout = ARCHITECTURES[key]
    return Pipeline([("prep", build_preprocessor(numeric, categorical)),
                     ("clf", NeuralNetClassifier(hidden=hidden, dropout=dropout))])
