"""Simple variational quantum classifier on the scikit-learn moons dataset."""

import pennylane as qml
from pennylane import numpy as np
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

dev = qml.device("default.qubit", wires=2)


@qml.qnode(dev)
def circuit(weights, x):
    """Encode 2D features with RY rotations, apply entangling RY layers, and measure Z mean."""
    qml.AngleEmbedding(x, wires=[0, 1], rotation="Y")
    qml.BasicEntanglerLayers(weights, wires=[0, 1], rotation=qml.RY)
    return qml.expval(0.5 * (qml.PauliZ(0) + qml.PauliZ(1)))


def quantum_model(weights, x):
    """Evaluate the variational quantum circuit."""
    return circuit(weights, x)


def mse_loss(weights, X_batch, y_batch):
    """Mean squared error between circuit predictions in [-1, 1] and {-1, +1} targets."""
    preds = quantum_model(weights, X_batch)
    return np.mean((preds - y_batch) ** 2)


def load_moons_data(n_samples=200, noise=0.1, test_size=0.2, random_state=42):
    """Generate moons data, split train/test first, and fit StandardScaler on train only."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test, scaler


def train(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    stepsize=0.05,
    n_layers=3,
    seed=42,
):
    """Train the quantum classifier with mini-batch Adam on {-1, +1} targets."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")

    rng = np.random.default_rng(seed)
    weights = np.array(rng.standard_normal((n_layers, 2)), requires_grad=True)
    y_train_pm = np.array(2 * y_train - 1, dtype=float, requires_grad=False)
    opt = qml.AdamOptimizer(stepsize=stepsize)

    loss_history = []
    n_samples = len(X_train)
    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        batch_costs = []
        for start in range(0, n_samples, batch_size):
            batch_idx = perm[start : start + batch_size]
            X_batch = np.array(X_train[batch_idx], dtype=float, requires_grad=False)
            y_batch = y_train_pm[batch_idx]
            weights, cost = opt.step_and_cost(
                lambda w: mse_loss(w, X_batch, y_batch),
                weights,
            )
            batch_costs.append(float(cost))
        loss_history.append(float(np.mean(batch_costs)))

    return weights, loss_history


def predict(weights, X):
    """Predict binary labels in {-1, +1} using vectorized circuit evaluation."""
    raw = quantum_model(weights, np.array(X, dtype=float, requires_grad=False))
    return np.where(raw >= 0, 1, -1)


def main():
    """Load moons data, train the classifier, print and return test accuracy."""
    X_train, X_test, y_train, y_test, _ = load_moons_data()
    weights, _ = train(X_train, y_train)
    predictions = predict(weights, X_test)
    acc = float(np.mean(predictions == (2 * y_test - 1)))
    print(f"Test accuracy: {acc:.2f}")
    return acc


if __name__ == "__main__":
    main()
