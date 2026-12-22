import numpy as np
import matplotlib.pyplot as plt

a = 4
eps = 1e-4


def F(x):
    x1, x2 = x
    return np.array([(x1 ** 2 + a ** 2) * x2 - a ** 3,
                     (x1 - a / 2) ** 2 + (x2 - a / 2) ** 2 - a ** 2])


def J(x):
    x1, x2 = x
    return np.array([[2 * x1 * x2, x1 ** 2 + a ** 2],
                     [2 * (x1 - a / 2), 2 * (x2 - a / 2)]])


def grafik():
    x1, x2 = np.meshgrid(np.linspace(-3, 7, 400), np.linspace(-3, 7, 400))
    f1, f2 = F((x1, x2))
    plt.contour(x1, x2, f1, levels=[0], colors="blue")
    plt.contour(x1, x2, f2, levels=[0], colors="red")
    plt.plot([], [], color="blue", label="(x1² + a²)x2 - a³ = 0")
    plt.plot([], [], color="red", label="(x1 - a/2)² + (x2 - a/2)² - a² = 0")
    plt.axhline(0, color="k", lw=0.5)
    plt.axvline(0, color="k", lw=0.5)
    plt.axis("equal")
    plt.grid()
    plt.legend()
    plt.title("Графическое определение корня")
    plt.show()


def metod_nyutona(x0, eps, max_iter=100):
    x = np.array(x0, dtype=float)
    k = 0
    print("Метод Ньютона")
    print(f"x0 = ({x[0]}, {x[1]})")
    while k < max_iter:
        x_new = x - np.linalg.solve(J(x), F(x))
        k += 1
        err = np.max(np.abs(x_new - x))
        print(f"Итерация {k}: x1 = {x_new[0]:.6f}, x2 = {x_new[1]:.6f}, погрешность = {err:.6f}")
        x = x_new
        if err < eps:
            break
    return x, k


grafik()

x0 = (6, 1.2)

x, k = metod_nyutona(x0, eps)

print("\nРезультаты:")
print(f"x1 = {x[0]:.6f}, x2 = {x[1]:.6f}, итераций: {k}")
print(f"F(x) = ({F(x)[0]:.6f}, {F(x)[1]:.6f})")