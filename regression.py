import numpy as np


def generate_data(n=100, slope=2.5, intercept=5, noise=3):
    np.random.seed(42)
    X = np.random.uniform(0, 10, n)
    y = slope * X + intercept + np.random.normal(0, noise, n)
    return X, y


def cost_function(X, y, w, b):
    n = len(y)
    predictions = w * X + b
    return np.sum((predictions - y) ** 2) / (2 * n)


def gradient_descent(X, y, lr=0.01, epochs=1000):
    w, b = 0.0, 0.0
    n = len(y)
    history = []
    for _ in range(epochs):
        predictions = w * X + b
        dw = np.sum((predictions - y) * X) / n
        db = np.sum(predictions - y) / n
        w -= lr * dw
        b -= lr * db
        history.append(cost_function(X, y, w, b))
    return w, b, history


def predict(X, w, b):
    return w * X + b
