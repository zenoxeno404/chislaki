A = [[-23, -7, 5, 2],
     [-7, -21, 4, 9],
     [9, 5, -31, -8],
     [0, 1, -2, 10]]
b = [-26, -55, -58, -24]
eps = 0.01
n = len(b)


def simple_iteration():
    x = [b[i] / A[i][i] for i in range(n)]
    k = 0
    while True:
        new = [(b[i] - sum(A[i][j] * x[j] for j in range(n) if j != i)) / A[i][i] for i in range(n)]
        k += 1
        err = max(abs(new[i] - x[i]) for i in range(n))
        x = new
        if err < eps:
            return x, k


def seidel():
    x = [b[i] / A[i][i] for i in range(n)]
    k = 0
    while True:
        old = x[:]
        for i in range(n):
            x[i] = (b[i] - sum(A[i][j] * x[j] for j in range(n) if j != i)) / A[i][i]
        k += 1
        if max(abs(x[i] - old[i]) for i in range(n)) < eps:
            return x, k


for name, method in (("Метод простых итераций", simple_iteration), ("Метод Зейделя", seidel)):
    x, k = method()
    print(name)
    print(f"Итераций: {k}")
    for i in range(n):
        print(f"x{i + 1} = {x[i]:.4f}")
    print()