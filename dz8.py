import numpy as np
import matplotlib.pyplot as plt

X_spline = np.array([0.0, 0.9, 1.8, 2.7, 3.6])
F_spline = np.array([0.0, 0.36892, 0.85408, 1.7856, 6.3138])
x_star = 1.5

X_mnk = np.array([-0.9, 0.0, 0.9, 1.8, 2.7, 3.6])
Y_mnk = np.array([-0.36892, 0.0, 0.36892, 0.85408, 1.7856, 6.3138])


def progonka(a, b, c, d):
    n = len(d)
    p = np.zeros(n)
    q = np.zeros(n)
    p[0] = -c[0] / b[0]
    q[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] + a[i] * p[i - 1]
        p[i] = -c[i] / m
        q[i] = (d[i] - a[i] * q[i - 1]) / m
    x = np.zeros(n)
    x[-1] = q[-1]
    for i in range(n - 2, -1, -1):
        x[i] = p[i] * x[i + 1] + q[i]
    return x


def cubic_spline(X, F):
    n = len(X) - 1
    h = np.diff(X)
    lower = np.r_[0, h[1:-1]]
    main = 2 * (h[:-1] + h[1:])
    upper = np.r_[h[1:-1], 0]
    slopes = np.diff(F) / h
    right = 3 * np.diff(slopes)
    c = np.zeros(n + 1)
    c[1:n] = progonka(lower, main, upper, right)
    a = F[:-1]
    b = slopes - h * (c[1:] + 2 * c[:-1]) / 3
    d = np.diff(c) / (3 * h)
    return a, b, c[:-1], d


def spline_value(X, coef, x):
    a, b, c, d = coef
    i = np.clip(np.searchsorted(X, x, side="right") - 1, 0, len(X) - 2)
    t = x - X[i]
    return a[i] + b[i] * t + c[i] * t ** 2 + d[i] * t ** 3


def mnk(X, Y, degree):
    A = np.array([[np.sum(X ** (i + j)) for j in range(degree + 1)] for i in range(degree + 1)])
    B = np.array([np.sum(Y * X ** i) for i in range(degree + 1)])
    return np.linalg.solve(A, B)


def polynomial(coef, x):
    return sum(c * x ** i for i, c in enumerate(coef))


def square_error(X, Y, coef):
    return np.sum((polynomial(coef, X) - Y) ** 2)


def part1():
    print("Часть 1. Кубический сплайн")
    coef = cubic_spline(X_spline, F_spline)
    print(f"{'отрезок':<14}{'a':>10}{'b':>10}{'c':>10}{'d':>10}")
    for i, (a, b, c, d) in enumerate(zip(*coef)):
        segment = f"[{X_spline[i]}; {X_spline[i + 1]}]"
        print(f"{segment:<14}{a:10.5f}{b:10.5f}{c:10.5f}{d:10.5f}")
    print(f"\nS({x_star}) = {spline_value(X_spline, coef, x_star):.6f}")
    return coef


def part2():
    print("\nЧасть 2. Метод наименьших квадратов")
    results = []
    for degree in (1, 2):
        coef = mnk(X_mnk, Y_mnk, degree)
        terms = " + ".join(f"({c:.6f})x^{i}" for i, c in enumerate(coef))
        print(f"\nМногочлен степени {degree}: P(x) = {terms}")
        print(f"Сумма квадратов ошибок Ф = {square_error(X_mnk, Y_mnk, coef):.6f}")
        results.append(coef)
    return results


def grafik(spline_coef, mnk_coefs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    x = np.linspace(X_spline[0], X_spline[-1], 300)
    ax1.plot(x, spline_value(X_spline, spline_coef, x), label="сплайн")
    ax1.plot(X_spline, F_spline, "ko", label="узлы")
    ax1.plot(x_star, spline_value(X_spline, spline_coef, x_star), "r*", ms=12, label="X*")
    ax1.set_title("Кубический сплайн")

    x = np.linspace(X_mnk[0], X_mnk[-1], 300)
    ax2.plot(X_mnk, Y_mnk, "ko-", label="таблица")
    for degree, coef in enumerate(mnk_coefs, start=1):
        ax2.plot(x, polynomial(coef, x), label=f"степень {degree}")
    ax2.set_title("МНК")

    for ax in (ax1, ax2):
        ax.grid()
        ax.legend()
    plt.show()


def main():
    spline_coef = part1()
    mnk_coefs = part2()
    grafik(spline_coef, mnk_coefs)


if __name__ == "__main__":
    main()