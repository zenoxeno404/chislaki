import numpy as np
from math import factorial

x_star = 3 * np.pi / 16


def f(x):
    return np.tan(x)


def d4f(x):
    t = np.tan(x)
    return 8 * t * (1 + t ** 2) * (2 + 3 * t ** 2)


def lagrange(X, Y, x):
    result = 0
    for i in range(len(X)):
        term = Y[i]
        for j in range(len(X)):
            if j != i:
                term *= (x - X[j]) / (X[i] - X[j])
        result += term
    return result


def print_lagrange(X, Y):
    print("\nМногочлен Лагранжа:")
    for i in range(len(X)):
        w = np.prod([X[i] - X[j] for j in range(len(X)) if j != i])
        factors = "".join(f"(x - {X[j]:.4f})" for j in range(len(X)) if j != i)
        print(f"  {'L(x) =' if i == 0 else '      +'} ({Y[i] / w:.6f}){factors}")


def divided_differences(X, Y):
    coef = np.array(Y, dtype=float)
    for k in range(1, len(X)):
        coef[k:] = (coef[k:] - coef[k - 1:-1]) / (X[k:] - X[:-k])
    return coef


def newton(X, coef, x):
    result = coef[-1]
    for i in range(len(coef) - 2, -1, -1):
        result = result * (x - X[i]) + coef[i]
    return result


def print_newton(X, coef):
    print("\nМногочлен Ньютона:")
    for i in range(len(coef)):
        factors = "".join(f"(x - {X[j]:.4f})" for j in range(i))
        print(f"  {'P(x) =' if i == 0 else '      +'} ({coef[i]:.6f}){factors}")


def error_estimate(X, x):
    M = d4f(X[-1])
    w = np.prod(x - X)
    return M / factorial(len(X)) * abs(w)


def solve(name, X):
    Y = f(X)
    coef = divided_differences(X, Y)
    L = lagrange(X, Y, x_star)
    P = newton(X, coef, x_star)

    print(f"\nВариант {name}")
    for i in range(len(X)):
        print(f"X{i} = {X[i]:.6f}   Y{i} = {Y[i]:.6f}")
    print_lagrange(X, Y)
    print_newton(X, coef)
    print(f"\ny(X*) = {f(x_star):.6f}")
    print(f"L(X*) = {L:.6f}")
    print(f"P(X*) = {P:.6f}")
    print(f"Погрешность Лагранжа: {abs(f(x_star) - L):.6f}")
    print(f"Погрешность Ньютона:  {abs(f(x_star) - P):.6f}")
    print(f"Оценка (3.9):         {error_estimate(X, x_star):.6f}")


solve("а", np.array([0, np.pi / 8, 2 * np.pi / 8, 3 * np.pi / 8]))
solve("б", np.array([0, np.pi / 8, np.pi / 3, 3 * np.pi / 8]))