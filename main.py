"""Predict a used car's price in Jordan from its age, with our own linear regression.

Steps:
  1. Load the data (car_age, price_JOD).
  2. Split it: 80% to learn from (train), 20% kept aside as an exam (test).
  3. Learn the line two ways: closed form and gradient descent.
  4. Check the answer against scikit-learn.
  5. Grade every model on the test set, next to a "just guess the average" baseline.
  6. Save the charts in images/.

Run:  python main.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from linreg import (
    fit_closed_form, fit_gradient_descent, predict,
    mae, rmse, r2_score, split_train_test,
)

HERE = Path(__file__).parent
IMAGES = HERE / "images"
IMAGES.mkdir(exist_ok=True)


def main() -> None:
    # 1. Load
    df = pd.read_csv(HERE / "data" / "cars_age_price.csv")
    x = df["car_age"].to_numpy(dtype=float)
    y = df["price_JOD"].to_numpy(dtype=float)
    print(f"Cars: {len(df):,} | age {x.min():.0f}-{x.max():.0f} years | "
          f"price {y.min():,.0f}-{y.max():,.0f} JOD")

    # 2. Split
    x_train, x_test, y_train, y_test = split_train_test(x, y, test_ratio=0.2, seed=42)
    print(f"Train: {len(x_train):,} cars | Test: {len(x_test):,} cars\n")

    # 3. Learn the line two ways (both only see the training cars)
    w_cf, b_cf = fit_closed_form(x_train, y_train)
    w_gd, b_gd, history = fit_gradient_descent(x_train, y_train, learning_rate=0.1, steps=200)

    # 4. scikit-learn, to check our own code
    sk = LinearRegression().fit(x_train.reshape(-1, 1), y_train)
    w_sk, b_sk = float(sk.coef_[0]), float(sk.intercept_)

    print("The learned line  price = w * age + b")
    print(f"  closed form      : w = {w_cf:9.2f}  b = {b_cf:10.2f}")
    print(f"  gradient descent : w = {w_gd:9.2f}  b = {b_gd:10.2f}")
    print(f"  scikit-learn     : w = {w_sk:9.2f}  b = {b_sk:10.2f}")
    print(f"  -> every year of age takes about {abs(w_cf):,.0f} JOD off the price\n")

    # 5. Grade on the test set (cars the models never saw)
    baseline = np.full_like(y_test, y_train.mean())  # guess the average price for every car
    rows = {
        "baseline (average)": baseline,
        "closed form": predict(x_test, w_cf, b_cf),
        "gradient descent": predict(x_test, w_gd, b_gd),
        "scikit-learn": sk.predict(x_test.reshape(-1, 1)),
    }
    print(f"{'model':<20}{'MAE (JOD)':>12}{'RMSE (JOD)':>12}{'R^2':>8}")
    for name, y_pred in rows.items():
        print(f"{name:<20}{mae(y_test, y_pred):>12,.0f}{rmse(y_test, y_pred):>12,.0f}"
              f"{r2_score(y_test, y_pred):>8.3f}")

    # 6. Charts
    # 6a. All test cars + the learned line
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x_test, y_test, s=8, alpha=0.25, label="test cars")
    ages = np.linspace(x.min(), x.max(), 100)
    ax.plot(ages, predict(ages, w_cf, b_cf), color="crimson", lw=2.5,
            label=f"price = {w_cf:,.0f} x age + {b_cf:,.0f}")
    ax.set(xlabel="car age (years)", ylabel="price (JOD)",
           title="Used cars in Jordan: price vs age", ylim=(0, np.percentile(y, 99)))
    ax.legend()
    fig.tight_layout()
    fig.savefig(IMAGES / "line_fit.png", dpi=120)

    # 6b. Gradient descent learning curve
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history)
    ax.set(xlabel="step", ylabel="MSE (training)", yscale="log",
           title="Gradient descent: the error going down step by step")
    fig.tight_layout()
    fig.savefig(IMAGES / "learning_curve.png", dpi=120)

    # 6c. Residuals: how wrong the line is for each test car
    residuals = y_test - predict(x_test, w_cf, b_cf)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(x_test, residuals, s=8, alpha=0.25)
    ax.axhline(0, color="crimson")
    ax.set(xlabel="car age (years)", ylabel="real - predicted (JOD)",
           title="Residuals: the line's mistakes", ylim=np.percentile(residuals, [1, 99]))
    fig.tight_layout()
    fig.savefig(IMAGES / "residuals.png", dpi=120)
    print(f"\nCharts saved in {IMAGES.name}/")


if __name__ == "__main__":
    main()
