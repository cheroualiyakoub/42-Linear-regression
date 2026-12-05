import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
THETAS_FILE = os.path.join(HERE, "thetas.txt")


def load_thetas(path):
    """Read theta0 and theta1 saved by train.py. Before training, both are 0."""
    try:
        with open(path) as f:
            values = f.read().split()
    except FileNotFoundError:
        print("No trained model found (run 'make train'): using theta0 = theta1 = 0")
        return 0.0, 0.0
    return float(values[0]), float(values[1])


def main():
    try:
        theta0, theta1 = load_thetas(THETAS_FILE)
    except (IndexError, ValueError):
        print(f"Error: {THETAS_FILE} is corrupted, run 'make train' again")
        return 1

    try:
        km = float(input("Mileage (km): "))
    except ValueError:
        print("Error: the mileage must be a number")
        return 1
    except EOFError:
        print("Error: no input")
        return 1

    if not math.isfinite(km) or km < 0:
        print("Error: the mileage must be a positive number")
        return 1

    price = theta0 + theta1 * km
    print(f"Estimated price: {price:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
