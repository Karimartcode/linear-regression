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
