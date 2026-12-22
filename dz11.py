import numpy as np
import matplotlib.pyplot as plt

x0, x1 = 1.0, 2.0
h = 0.1


def q(x):
    return 2 / (x ** 2 * (x + 1))


def exact(x):
    return 1 / x + 1


def progonka(a, b, c, d):
    n = len(d)
    p = np.zeros(n)
    r = np.zeros(n)
    p[0] = -c[0] / b[0]
    r[0] = d[0] / b[0]
    for i in range(1, n):
        m = b[i] + a[i] * p[i - 1]
        p[i] = -c[i] / m
        r[i] = (d[i] - a[i] * r[i - 1]) / m
    y = np.zeros(n)
    y[-1] = r[-1]
    for i in range(n - 2, -1, -1):
        y[i] = p[i] * y[i + 1] + r[i]
    return y


def finite_difference(h):
    x = np.linspace(x0, x1, round((x1 - x0) / h) + 1)
    n = len(x)
    a, b, c, d = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)

    b[0] = -1 / h - h / 2 * q(x[0])
    c[0] = 1 / h
    d[0] = -1

    for i in range(1, n - 1):
        a[i] = 1 / h ** 2
        b[i] = -2 / h ** 2 - q(x[i])
        c[i] = 1 / h ** 2
        d[i] = 0

    a[-1] = 4 / h
    b[-1] = 2 - 4 / h - 2 * h * q(x[-1])
    d[-1] = 4

    return x, progonka(a, b, c, d)


def print_table(x, y):
    print("Конечно-разностный метод")
    print(f"{'x':>5}{'y':>12}{'точное':>12}{'погрешность':>14}")
    for xi, yi in zip(x, y):
        print(f"{xi:5.1f}{yi:12.6f}{exact(xi):12.6f}{abs(yi - exact(xi)):14.6f}")


def grafik(x, y):
    t = np.linspace(x0, x1, 300)
    plt.plot(t, exact(t), "k", label="точное решение")
    plt.plot(x, y, "ro--", label="конечно-разностный метод")
    plt.grid()
    plt.legend()
    plt.title("Краевая задача")
    plt.show()


def main():
    x, y = finite_difference(h)
    print_table(x, y)
    grafik(x, y)


if __name__ == "__main__":
    main()