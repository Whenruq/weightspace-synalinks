"""Small reproducible tasks. Train/validation splits are disjoint; the
optimizer only ever sees the train split."""
import numpy as np


def xor_task(seed=0, n_val=200):
    """Train: the 4 XOR corners. Validation: jittered corners, label by quadrant."""
    X_train = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
    y_train = np.array([0., 1., 1., 0.])
    rng = np.random.default_rng(seed)
    corners = X_train[rng.integers(0, 4, n_val)]
    X_val = corners + rng.normal(0, 0.12, corners.shape)
    y_val = ((X_val[:, 0] > 0.5) ^ (X_val[:, 1] > 0.5)).astype(float)
    return X_train, y_train, X_val, y_val


def moons_task(seed=0, n=400, noise=0.12):
    """Two interleaving half-circles, seeded shuffle, 300 train / 100 val."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    t1 = rng.uniform(0, np.pi, n1)
    t2 = rng.uniform(0, np.pi, n - n1)
    X = np.vstack([
        np.column_stack([np.cos(t1), np.sin(t1)]),
        np.column_stack([1 - np.cos(t2), 0.5 - np.sin(t2)]),
    ]) + rng.normal(0, noise, (n, 2))
    y = np.array([0.] * n1 + [1.] * (n - n1))
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]
    return X[:300], y[:300], X[300:], y[300:]


def circles_task(seed=0, n=400, noise=0.08):
    """Concentric circles: needs a genuinely nonlinear boundary."""
    rng = np.random.default_rng(seed)
    n1 = n // 2
    t1, t2 = rng.uniform(0, 2 * np.pi, n1), rng.uniform(0, 2 * np.pi, n - n1)
    X = np.vstack([
        np.column_stack([np.cos(t1), np.sin(t1)]),
        0.45 * np.column_stack([np.cos(t2), np.sin(t2)]),
    ]) + rng.normal(0, noise, (n, 2))
    y = np.array([0.] * n1 + [1.] * (n - n1))
    idx = rng.permutation(n)
    X, y = X[idx], y[idx]
    return X[:300], y[:300], X[300:], y[300:]


def blobs3_task(seed=0, n=450, noise=0.35):
    """3-class Gaussian blobs, one-hot targets (softmax output)."""
    rng = np.random.default_rng(seed)
    centers = np.array([[-1.2, -1.0], [1.2, -0.8], [0.0, 1.3]])
    per = n // 3
    X = np.vstack([c + rng.normal(0, noise, (per, 2)) for c in centers])
    y = np.eye(3)[np.repeat(np.arange(3), per)]
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    cut = int(len(X) * 0.75)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def sine_task(seed=0, n=300, noise=0.05):
    """Regression: y = sin(2x) on [-pi, pi], identity output."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi, np.pi, (n, 1))
    y = np.sin(2 * x) + rng.normal(0, noise, (n, 1))
    idx = rng.permutation(n)
    x, y = x[idx], y[idx]
    return x[:225], y[:225], x[225:], y[225:]
