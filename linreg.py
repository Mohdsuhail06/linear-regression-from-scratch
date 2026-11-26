"""Simple linear regression (y_hat = w*x + b) written from scratch with NumPy.

No machine learning library is used here. Every formula is the one from the book:
  - closed form (least squares)      -> fit_closed_form
  - gradient descent (step by step)  -> fit_gradient_descent
  - error metrics: MAE, MSE, RMSE, R^2
"""
import numpy as np


def predict(x: np.ndarray, w: float, b: float) -> np.ndarray:
    """Apply the line: y_hat = w*x + b, to every x at once."""
    return w * x + b


def fit_closed_form(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Find the best w and b directly (least squares, chapter 6).

    w = sum((x - x_mean) * (y - y_mean)) / sum((x - x_mean)^2)
    b = y_mean - w * x_mean
    """
    x_mean = x.mean()
    y_mean = y.mean()
    w = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
    b = y_mean - w * x_mean
    return float(w), float(b)


def fit_gradient_descent(
    x: np.ndarray, y: np.ndarray, learning_rate: float = 0.1, steps: int = 1000
) -> tuple[float, float, list[float]]:
    """Find w and b by walking downhill on the MSE, one small step at a time (chapter 7).

    We first rescale x to "standard units" (mean 0, spread 1). Without this,
    big x values make the steps for w and b very different in size, and the
    walk either crawls or explodes. At the end we convert w and b back to
    the original units, so the answer means the same thing as the closed form.

    Returns w, b and the MSE after every step (to draw the learning curve).
    """
    x_mean, x_std = x.mean(), x.std()
    xs = (x - x_mean) / x_std          # scaled x

    w, b = 0.0, 0.0                    # start from a flat line at zero
    n = len(x)
    history = []
    for _ in range(steps):
        y_hat = w * xs + b
        error = y - y_hat
        grad_w = -(2 / n) * np.sum(xs * error)   # slope of the loss in the w direction
        grad_b = -(2 / n) * np.sum(error)        # slope of the loss in the b direction
        w -= learning_rate * grad_w              # step downhill
        b -= learning_rate * grad_b
        history.append(float(np.mean(error ** 2)))

    # Back to original units: y = w*(x - mean)/std + b  ->  y = (w/std)*x + (b - w*mean/std)
    w_original = w / x_std
    b_original = b - w * x_mean / x_std
    return float(w_original), float(b_original), history


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error: on average, how many JOD are we off?"""
    return float(np.mean(np.abs(y_true - y_pred)))


def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Squared Error: average of the squared errors (punishes big misses)."""
    return float(np.mean((y_true - y_pred) ** 2))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root of MSE: back in JOD, so it is easy to read."""
    return float(np.sqrt(mse(y_true, y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R^2 = 1 - SS_res / SS_tot. 1 = perfect, 0 = no better than guessing the mean."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def split_train_test(
    x: np.ndarray, y: np.ndarray, test_ratio: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the rows, keep test_ratio of them aside as an exam the model never sees."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_test = int(len(x) * test_ratio)
    test_idx, train_idx = order[:n_test], order[n_test:]
    return x[train_idx], x[test_idx], y[train_idx], y[test_idx]
