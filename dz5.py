import numpy as np
import matplotlib.pyplot as plt

eps = 1e-4


def f(x):
    return np.sqrt(1 - x ** 2) - np.exp(x) + 0.1


def df(x):
    return -x / np.sqrt(1 - x ** 2) - np.exp(x)


def fi(x):
    return np.log(np.sqrt(1 - x ** 2) + 0.1)


def dfi(x):
    return -x / (np.sqrt(1 - x ** 2) * (np.sqrt(1 - x ** 2) + 0.1))


def grafik():

    x = np.linspace(0, 1, 300)
    plt.plot(x, np.sqrt(1 - x ** 2) + 0.1, label="y = √(1 - x²) + 0.1")
    plt.plot(x, np.exp(x), label="y = eˣ")
    plt.axhline(0, color="k", lw=0.5)
    plt.grid()
    plt.legend()
    plt.title("Графическое определение корня")
    plt.show()


def otdelenie():

    print("Отделение корня (таблица значений f(x)):")
    for x in np.arange(0, 1.01, 0.1):
        x = min(x, 1.0)
        print(f"x = {x:.1f}   f(x) = {f(x):.4f}")


def prostaya_iteraciya(x0, eps, max_iter=100):
    x = x0
    k = 0
    print("\nМетод простой итерации: x = ln(sqrt(1 - x²) + 0.1)")
    print(f"Проверка сходимости: |φ'(x0)| = {abs(dfi(x0)):.4f} < 1")
    print(f"x0 = {x0}")
    while k < max_iter:
        x_new = fi(x)
        k += 1
        print(f"Итерация {k}: x = {x_new:.6f}, |x_k - x_(k-1)| = {abs(x_new - x):.6f}")
        if abs(x_new - x) < eps:
            x = x_new
            break
        x = x_new
    return x, k


def metod_nyutona(x0, eps, max_iter=100):
    x = x0
    k = 0
    print("\nМетод Ньютона: x_(k+1) = x_k - f(x_k)/f'(x_k)")
    print(f"x0 = {x0}")
    while k < max_iter:
        x_new = x - f(x) / df(x)
        k += 1
        print(f"Итерация {k}: x = {x_new:.6f}, |x_k - x_(k-1)| = {abs(x_new - x):.6f}")
        if abs(x_new - x) < eps:
            x = x_new
            break
        x = x_new
    return x, k


otdelenie()
grafik()


x0 = 0.1

x1, k1 = prostaya_iteraciya(x0, eps)
x2, k2 = metod_nyutona(x0, eps)

print("\nРезультаты:")
print(f"Простая итерация: x = {x1:.6f}, итераций: {k1}, f(x) = {f(x1):.6f}")
print(f"Ньютон:           x = {x2:.6f}, итераций: {k2}, f(x) = {f(x2):.6f}")