"""A two-layer neural network in plain NumPy that reads handwritten digits."""
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X / 16.0, y, test_size=0.2, random_state=0)
W1, b1 = rng.normal(0, 0.1, (64, 64)), np.zeros(64)
W2, b2 = rng.normal(0, 0.1, (64, 10)), np.zeros(10)

def forward(x):
    h = np.maximum(0, x @ W1 + b1)
    z = h @ W2 + b2
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return h, p / p.sum(axis=1, keepdims=True)

for epoch in range(60):
    order = rng.permutation(len(Xtr))
    for i in range(0, len(Xtr), 32):
        idx = order[i:i + 32]
        x, t = Xtr[idx], ytr[idx]
        h, p = forward(x)
        p[np.arange(len(t)), t] -= 1          # gradient of softmax cross-entropy
        p /= len(t)
        dh = (p @ W2.T) * (h > 0)             # backpropagate through ReLU
        W2 -= 0.2 * h.T @ p;  b2 -= 0.2 * p.sum(0)
        W1 -= 0.2 * x.T @ dh; b1 -= 0.2 * dh.sum(0)

print(f"test accuracy {(forward(Xte)[1].argmax(1) == yte).mean():.3f}")
