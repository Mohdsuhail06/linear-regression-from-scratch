# Linear Regression from Scratch

Predicts the price of a used car in Jordan from **its age only**, using a straight line:

```
price = w * age + b
```

The line is learned **without any ML library**, in plain NumPy, two ways:

1. **Closed form (least squares):** one formula gives the best `w` and `b` directly.
2. **Gradient descent:** start with a flat line and walk downhill on the error (MSE), one small step at a time.

Then the answer is checked against `scikit-learn`'s `LinearRegression`. All three must agree.

## How to run

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py          # train, compare, print results, save charts
python -m pytest -v     # run the 7 tests
```

## Results

9,691 cars, split 80% train / 20% test (the test cars are never used for learning).

| | w (JOD per year) | b (JOD) |
|---|---|---|
| closed form | -608.09 | 18,826.48 |
| gradient descent | -608.09 | 18,826.48 |
| scikit-learn | -608.09 | 18,826.48 |

**Every year of age takes about 608 JOD off the price.**

Scores on the test set:

| model | MAE (JOD) | RMSE (JOD) | R² |
|---|---|---|---|
| baseline (always guess the average price) | 8,902 | 13,358 | 0.00 |
| our line | 6,980 | 12,027 | 0.19 |

The line beats guessing the average, but **R² = 0.19**: age alone explains only about 19% of why prices differ.
A 5-year-old Mercedes and a 5-year-old Kia get the same prediction, so age is not enough.

![line](images/line_fit.png)
![learning curve](images/learning_curve.png)
![residuals](images/residuals.png)

## Files

| file | what it does |
|---|---|
| `linreg.py` | the math: closed form, gradient descent, MAE / MSE / RMSE / R², train/test split |
| `main.py` | loads the data, trains, compares with scikit-learn, prints results, saves charts |
| `tests/test_linreg.py` | 7 tests (perfect line, hand example, GD = closed form, metrics, split) |
| `data/cars_age_price.csv` | two columns (age, price) taken from my [cars-data-cleaning](https://github.com/Mohdsuhail06/cars-data-cleaning) project |

## Limitations

- **One feature only.** Brand, model, mileage and fuel matter a lot; that is the next project (multiple linear regression).
- **A straight line goes below zero:** after about 31 years it predicts a negative price, which is impossible.
- Some cars have age -1 or -2 (model year newer than the listing year); they were kept as they are.

## Data source

Jordan used-car listings, [Mendeley Data](https://data.mendeley.com/datasets/ddcz486x5t), licensed **CC BY 4.0**.
