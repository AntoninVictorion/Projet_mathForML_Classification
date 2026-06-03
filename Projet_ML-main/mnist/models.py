import numpy as np


# =================================================================
# Linear model
# =================================================================
def train_linear_model(X, y, num_classes=10, epochs=300, lr=0.1, verbose=True):
    """
    X : (n_samples, n_features)
    y : (n_samples,) ou one-hot (n_samples, num_classes)
    """

    n, d = X.shape

    # Si y n'est pas one-hot → on convertit
    if len(y.shape) == 1:
        Y = np.zeros((n, num_classes))
        Y[np.arange(n), y] = 1
    else:
        Y = y

    # Initialisation
    A = np.random.randn(num_classes, d) * 0.1
    b = np.zeros(num_classes)

    def softmax(o):
        o = o - np.max(o, axis=1, keepdims=True)
        exp_o = np.exp(o)
        return exp_o / np.sum(exp_o, axis=1, keepdims=True)

    losses = []

    for epoch in range(epochs):

        # Forward
        o = X @ A.T + b
        probs = softmax(o)

        # Loss
        epsilon = 1e-15
        correct_probs = probs[np.arange(n), np.argmax(Y, axis=1)]
        correct_probs = np.clip(correct_probs, epsilon, 1.0)
        loss = -np.mean(np.log(correct_probs))
        losses.append(loss)

        # Gradient
        error = probs - Y
        dA = error.T @ X / n
        db = np.mean(error, axis=0)

        # Update
        A -= lr * dA
        b -= lr * db

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch} - Loss: {loss:.4f}")

    return A, b, losses


def predict_linear(X, A, b):
    o = X @ A.T + b
    return np.argmax(o, axis=1)


def accuracy_linear(X, y, A, b):
    y_pred = predict_linear(X, A, b)

    if len(y.shape) > 1:
        y = np.argmax(y, axis=1)

    return np.mean(y_pred == y)


# =================================================================
# Model with hidden layer
# =================================================================
def train_mlp(X, y, hidden_layers=[128], epochs=300, lr=0.1, verbose=True):
    """
    MLP générique (H=1 ou H=2 ou plus)

    X : (n, d)
    y : (n,) ou one-hot
    hidden_layers : ex [128] ou [128, 64]
    """

    n, d = X.shape
    num_classes = 10

    # One-hot encoding si nécessaire
    if len(y.shape) == 1:
        Y = np.zeros((n, num_classes))
        Y[np.arange(n), y] = 1
    else:
        Y = y

    # ===== INIT PARAMS =====
    layers = [d] + hidden_layers + [num_classes]
    params = {}

    for i in range(len(layers) - 1):
        params[f"A{i+1}"] = np.random.randn(layers[i+1], layers[i]) * np.sqrt(2 / layers[i])
        params[f"b{i+1}"] = np.zeros(layers[i+1])

    # ===== ACTIVATIONS =====
    def relu(x):
        return np.maximum(0, x)

    def relu_deriv(x):
        return (x > 0).astype(float)

    def softmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)

    losses = []

    # ===== TRAIN LOOP =====
    for epoch in range(epochs):

        cache = {"A0": X}
        Z = X

        # Forward pass dynamique
        for i in range(1, len(layers)):
            Z = Z @ params[f"A{i}"].T + params[f"b{i}"]
            cache[f"Z{i}"] = Z

            if i < len(layers) - 1:
                Z = relu(Z)
                cache[f"A{i}"] = Z

        probs = softmax(Z)

        # Loss
        eps = 1e-15
        correct = probs[np.arange(n), np.argmax(Y, axis=1)]
        loss = -np.mean(np.log(np.clip(correct, eps, 1)))
        losses.append(loss)

        # Backprop
        dZ = (probs - Y) / n

        for i in reversed(range(1, len(layers))):
            A_prev = cache[f"A{i-1}"] if i > 1 else X

            dA = dZ.T @ A_prev
            db = np.sum(dZ, axis=0)

            if i > 1:
                dZ = (dZ @ params[f"A{i}"]) * relu_deriv(cache[f"Z{i-1}"])

            params[f"A{i}"] -= lr * dA
            params[f"b{i}"] -= lr * db

        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch} - Loss: {loss:.4f}")

    return params, losses


def predict_mlp(X, params, hidden_layers=[128]):
    def relu(x):
        return np.maximum(0, x)

    def softmax(x):
        x = x - np.max(x, axis=1, keepdims=True)
        return np.exp(x) / np.sum(np.exp(x), axis=1, keepdims=True)

    Z = X
    L = len(hidden_layers) + 1

    for i in range(1, L + 1):
        Z = Z @ params[f"A{i}"].T + params[f"b{i}"]
        if i < L:
            Z = relu(Z)

    return np.argmax(softmax(Z), axis=1)


def accuracy_mlp(X, y, params, hidden_layers=[128]):
    y_pred = predict_mlp(X, params, hidden_layers)

    if len(y.shape) > 1:
        y = np.argmax(y, axis=1)

    return np.mean(y_pred == y)
