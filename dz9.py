import numpy as np

X = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
Y = np.array([0.0, 0.40547, 0.69315, 0.91629, 1.0986])
x_star = 2.0

X0, X1 = -1.0, 1.0
steps = (0.5, 0.25)


def derivatives(X, Y, x):
    i = int(np.argmin(np.abs(X - x)))
    h = X[1] - X[0]
    left = (Y[i] - Y[i - 1]) / h
    right = (Y[i + 1] - Y[i]) / h
    first = (Y[i + 1] - Y[i - 1]) / (2 * h)
    second = (Y[i + 1] - 2 * Y[i] + Y[i - 1]) / h ** 2
    return left, right, first, second


def f(x):
    return x / (3 * x + 4) ** 3


def d2f(x):
    u = 3 * x + 4
    return 18 / u ** 4 - 144 / u ** 5


def d4f(x):
    u = 3 * x + 4
    return 3240 / u ** 6 - 38880 / u ** 7


def nodes(a, b, h):
    return np.linspace(a, b, round((b - a) / h) + 1)


def rectangles(a, b, h):
    x = nodes(a, b, h)
    return h * np.sum(f((x[:-1] + x[1:]) / 2))


def trapezoids(a, b, h):
    y = f(nodes(a, b, h))
    return h * (y[0] / 2 + np.sum(y[1:-1]) + y[-1] / 2)


def simpson(a, b, h):
    y = f(nodes(a, b, h))
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2]) + 2 * np.sum(y[2:-1:2]) + y[-1])


def runge_romberg(F1, F2, h1, h2, p):
    return F2 + (F2 - F1) / ((h1 / h2) ** p - 1)


def max_abs(func, a, b):
    return np.max(np.abs(func(np.linspace(a, b, 10001))))


def exact_integral(a, b):
    def F(x):
        u = 3 * x + 4
        return (-1 / u + 2 / u ** 2) / 9
    return F(b) - F(a)


def part1():
    print("Часть 1. Численное дифференцирование")
    left, right, first, second = derivatives(X, Y, x_star)
    print(f"Левая производная:   {left:.5f}")
    print(f"Правая производная:  {right:.5f}")
    print(f"y'({x_star}) = {first:.5f}")
    print(f"y''({x_star}) = {second:.5f}")


def part2():
    print("\nЧасть 2. Численное интегрирование")
    exact = exact_integral(X0, X1)
    M2 = max_abs(d2f, X0, X1)
    M4 = max_abs(d4f, X0, X1)
    methods = (
        ("Прямоугольники", rectangles, 2, lambda h: M2 * h ** 2 * (X1 - X0) / 24),
        ("Трапеции", trapezoids, 2, lambda h: M2 * h ** 2 * (X1 - X0) / 12),
        ("Симпсон", simpson, 4, lambda h: M4 * h ** 4 * (X1 - X0) / 180),
    )
    print(f"Точное значение: {exact:.6f}")
    for name, method, p, estimate in methods:
        print(f"\n{name}")
        values = []
        for h in steps:
            F = method(X0, X1, h)
            values.append(F)
            print(f"h = {h}: F = {F:.6f}, погрешность = {abs(F - exact):.6f}, оценка = {estimate(h):.6f}")
        refined = runge_romberg(*values, *steps, p)
        print(f"Рунге-Ромберг: F = {refined:.6f}, погрешность = {abs(refined - exact):.6f}")


def main():
    part1()
    part2()


if __name__ == "__main__":
    main()