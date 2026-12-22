import numpy as np
import matplotlib.pyplot as plt

a, b = 1.0, 2.0
y0 = 1.0
h = 0.1


def f(x, y):
    return -y ** 2 - 1 / x ** 4


def exact(x):
    return (x - np.tan((x - 1) / x)) / x ** 2


def euler_step(x, y, h):
    return y + h * f(x, y)


def improved_euler_step(x, y, h):
    y_half = y + h / 2 * f(x, y)
    return y + h * f(x + h / 2, y_half)


def runge_kutta_step(x, y, h):
    k1 = h * f(x, y)
    k2 = h * f(x + h / 2, y + k1 / 2)
    k3 = h * f(x + h / 2, y + k2 / 2)
    k4 = h * f(x + h, y + k3)
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def solve(step, x, y0, h):
    y = np.zeros_like(x)
    y[0] = y0
    for i in range(len(x) - 1):
        y[i + 1] = step(x[i], y[i], h)
    return y


def print_table(name, x, y):
    print(f"\n{name}")
    print(f"{'x':>5}{'y':>12}{'точное':>12}{'погрешность':>14}")
    for xi, yi in zip(x, y):
        print(f"{xi:5.1f}{yi:12.6f}{exact(xi):12.6f}{abs(yi - exact(xi)):14.6f}")


def grafik(x, solutions):
    t = np.linspace(a, b, 300)
    plt.plot(t, exact(t), "k", label="точное решение")
    for name, y in solutions.items():
        plt.plot(x, y, "o--", label=name)
    plt.grid()
    plt.legend()
    plt.title("Задача Коши")
    plt.show()


def main():
    x = np.linspace(a, b, round((b - a) / h) + 1)
    methods = {
        "Метод Эйлера": euler_step,
        "Первый улучшенный метод Эйлера": improved_euler_step,
        "Метод Рунге-Кутты 4-го порядка": runge_kutta_step,
    }
    solutions = {name: solve(step, x, y0, h) for name, step in methods.items()}
    for name, y in solutions.items():
        print_table(name, x, y)
    grafik(x, solutions)


if __name__ == "__main__":
    main()