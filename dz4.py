import numpy as np


def off_diagonal_norm(a):
    return np.sqrt(np.sum(np.triu(a, 1) ** 2))


def max_off_diagonal(a):
    upper = np.abs(np.triu(a, 1))
    i, j = np.unravel_index(np.argmax(upper), a.shape)
    return int(i), int(j)


def rotation_angle(a, i, j):
    if np.isclose(a[i, i], a[j, j]):
        return np.pi / 4 * np.sign(a[i, j])
    return 0.5 * np.arctan(2 * a[i, j] / (a[i, i] - a[j, j]))


def rotation_matrix(n, i, j, phi):
    u = np.eye(n)
    u[i, i] = u[j, j] = np.cos(phi)
    u[i, j] = -np.sin(phi)
    u[j, i] = np.sin(phi)
    return u


def print_iteration(k, i, j, phi, a):
    print(f"\nИтерация {k}: элемент ({i + 1},{j + 1}), phi = {phi:.6f}")
    print(np.round(a, 6))
    print(f"t{k} = {off_diagonal_norm(a):.6f}")


def jacobi_rotation(matrix, eps):
    a = np.array(matrix, dtype=float)
    n = len(a)
    h = np.eye(n)
    k = 0
    print(f"t0 = {off_diagonal_norm(a):.6f}")
    while off_diagonal_norm(a) >= eps:
        k += 1
        i, j = max_off_diagonal(a)
        phi = rotation_angle(a, i, j)
        u = rotation_matrix(n, i, j, phi)
        a = u.T @ a @ u
        h = h @ u
        print_iteration(k, i, j, phi, a)
    return np.diag(a), h


def print_result(values, vectors):
    print()
    for i, value in enumerate(values):
        print(f"lambda{i + 1} = {value:.6f}, h{i + 1} = {np.round(vectors[:, i], 6)}")


def main():
    matrix = [[5, 5, 3],
              [5, -4, 1],
              [3, 1, 2]]
    values, vectors = jacobi_rotation(matrix, eps=0.15)
    print_result(values, vectors)


if __name__ == "__main__":
    main()