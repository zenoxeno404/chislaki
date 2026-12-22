from fractions import Fraction

A = [[9, -5, -6, 3],
     [1, -7, 1, 0],
     [3, -4, 9, 0],
     [6, -1, 9, 8]]
b = [-8, 38, 47, -8]

n = len(A)
M = [[Fraction(v) for v in A[i]] + [Fraction(b[i])] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
det = Fraction(1)

for k in range(n):
    p = max(range(k, n), key=lambda i: abs(M[i][k]))
    if M[p][k] == 0:
        raise ValueError("Матрица вырождена")
    if p != k:
        M[k], M[p] = M[p], M[k]
        det = -det
    det *= M[k][k]
    M[k] = [v / M[k][k] for v in M[k]]
    for i in range(n):
        if i != k:
            f = M[i][k]
            M[i] = [u - f * v for u, v in zip(M[i], M[k])]

x = [row[n] for row in M]
inv = [row[n + 1:] for row in M]

for i in range(n):
    print(f"x{i + 1} = {float(x[i]):.6f}")

print(f"\ndet = {det}")

print("\nОбратная матрица:")
for row in inv:
    print(" ".join(f"{float(v):10.6f}" for v in row))