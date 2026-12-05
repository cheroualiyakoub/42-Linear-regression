import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "data.csv")
THETAS_FILE = os.path.join(HERE, "thetas.txt")


class FtLinearRegression:
    """Linear regression: price = theta0 + theta1 * km, trained with gradient descent."""

    def __init__(self, x, y, learning_rate=0.1, iterations=1000):
        self.x = list(x)
        self.y = list(y)
        if len(self.x) == 0 or len(self.x) != len(self.y):
            raise ValueError("x and y must be non-empty and have the same length")
        self.m = len(self.x)
        self.lr = learning_rate
        self.iterations = iterations

        # normalization (z-score), computed once from the training data
        self.mu = self._mean(self.x)
        self.sigma = self._std(self.x)
        if self.sigma == 0:
            raise ValueError("km has zero variance, cannot normalize")
        self.x_norm = [(v - self.mu) / self.sigma for v in self.x]

        # model parameters, in normalized space
        self.w = 0.0  # slope      (theta1)
        self.b = 0.0  # intercept  (theta0)

    # ---- small math helpers ----
    @staticmethod
    def _mean(values):
        total = 0
        for v in values:
            total += v
        return total / len(values)

    @classmethod
    def _std(cls, values):
        mu = cls._mean(values)
        total = 0
        for v in values:
            total += (v - mu) ** 2
        return math.sqrt(total / len(values))

    # ---- model ----
    def _predict_norm(self, z):
        return self.w * z + self.b

    def estimate(self, km):
        """Predicted price for a raw km value."""
        return self._predict_norm((km - self.mu) / self.sigma)

    def cost(self):
        """J = 1/(2m) * sum((prediction - price)^2)"""
        total = 0
        for z, y in zip(self.x_norm, self.y):
            total += (self._predict_norm(z) - y) ** 2
        return total / (2 * self.m)

    def train(self):
        for i in range(self.iterations):
            sum_err = 0.0
            sum_err_x = 0.0
            for z, y in zip(self.x_norm, self.y):
                error = self._predict_norm(z) - y
                sum_err += error
                sum_err_x += error * z
            # both steps use the old w and b, then both are applied
            step_b = self.lr * sum_err / self.m
            step_w = self.lr * sum_err_x / self.m
            self.b -= step_b
            self.w -= step_w
            if i % 100 == 0:
                print(f"iteration {i:5d}   cost {self.cost():14.2f}")

    def thetas(self):
        """(theta0, theta1) in real units: price = theta0 + theta1 * km"""
        theta1 = self.w / self.sigma                     # slope
        theta0 = self.b - self.w * self.mu / self.sigma  # intercept
        return theta0, theta1

    # ---- precision (regression metrics) ----
    def mae(self):
        """(1/m) * sum |prediction - price|"""
        total = 0
        for km, y in zip(self.x, self.y):
            total += abs(self.estimate(km) - y)
        return total / self.m

    def mse(self):
        """(1/m) * sum (prediction - price)^2"""
        total = 0
        for km, y in zip(self.x, self.y):
            total += (self.estimate(km) - y) ** 2
        return total / self.m

    def rmse(self):
        return math.sqrt(self.mse())

    def r2(self):
        """1 - SSE / SST"""
        y_mean = self._mean(self.y)
        sse = 0
        sst = 0
        for km, y in zip(self.x, self.y):
            sse += (self.estimate(km) - y) ** 2
            sst += (y - y_mean) ** 2
        if sst == 0:
            raise ValueError("all prices are identical, R2 is undefined")
        return 1 - sse / sst

    def summary(self):
        theta0, theta1 = self.thetas()
        print(f"theta0 (intercept): {theta0:14.4f}")
        print(f"theta1 (slope):     {theta1:14.6f}")
        print(f"MAE:                {self.mae():14.2f}")
        print(f"RMSE:               {self.rmse():14.2f}")
        print(f"R2:                 {self.r2():14.6f}")


def read_data(path):
    """Read the km and price columns of the csv file."""
    km = []
    price = []
    with open(path) as f:
        for row in csv.DictReader(f):
            km.append(float(row["km"]))
            price.append(float(row["price"]))
    return km, price


def save_thetas(path, theta0, theta1):
    """The model is just two numbers: one per line."""
    with open(path, "w") as f:
        f.write(f"{theta0}\n{theta1}\n")


def main():
    try:
        km, price = read_data(DATA_FILE)
        model = FtLinearRegression(km, price)
    except FileNotFoundError:
        print(f"Error: {DATA_FILE} not found")
        return 1
    except (KeyError, ValueError) as error:
        print(f"Error: invalid data file ({error})")
        return 1

    model.train()
    model.summary()

    theta0, theta1 = model.thetas()
    save_thetas(THETAS_FILE, theta0, theta1)
    print(f"Model saved in {THETAS_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
