import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data.csv")
THETAS_FILE = os.path.join(HERE, "thetas.txt")


def read_data(path):
    """Read the km and price columns of the csv file."""
    km = []
    price = []
    with open(path) as f:
        for row in csv.DictReader(f):
            km.append(float(row["km"]))
            price.append(float(row["price"]))
    return km, price


def load_thetas(path):
    """Read theta0 and theta1 saved by train.py."""
    with open(path) as f:
        values = f.read().split()
    return float(values[0]), float(values[1])


def precision(km, price, theta0, theta1):
    """Regression metrics (precision is a classification word: here we measure the fit)."""
    m = len(km)
    y_mean = sum(price) / m
    abs_sum = 0
    sse = 0
    sst = 0
    for x, y in zip(km, price):
        error = theta0 + theta1 * x - y
        abs_sum += abs(error)
        sse += error ** 2
        sst += (y - y_mean) ** 2
    if sst == 0:
        raise ValueError("all prices are identical, R2 is undefined")
    mae = abs_sum / m
    mse = sse / m
    return mae, mse, math.sqrt(mse), 1 - sse / sst


def main():
    try:
        km, price = read_data(DATA_FILE)
        theta0, theta1 = load_thetas(THETAS_FILE)
        mae, mse, rmse, r2 = precision(km, price, theta0, theta1)
    except FileNotFoundError as error:
        print(f"Error: {error.filename} not found (run 'make train' first)")
        return 1
    except (KeyError, ValueError, IndexError) as error:
        print(f"Error: invalid file ({error})")
        return 1

    print(f"theta0 (intercept): {theta0:14.4f}")
    print(f"theta1 (slope):     {theta1:14.6f}")
    print(f"MAE  (mean absolute error):     {mae:12.2f}")
    print(f"MSE  (mean squared error):      {mse:12.2f}")
    print(f"RMSE (root mean squared error): {rmse:12.2f}")
    print(f"R2   (explained variation):     {r2:12.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
