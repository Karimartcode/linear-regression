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


def evaluate(y_true, y_pred):
    n = len(y_true)
    mse = np.sum((y_true - y_pred) ** 2) / n
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return {"mse": mse, "rmse": rmse, "r2": r2}


def feature_scaling(X):
    mean = np.mean(X)
    std = np.std(X)
    return (X - mean) / std, mean, std
