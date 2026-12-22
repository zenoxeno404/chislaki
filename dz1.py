a = [0, -4, -1, 6, 4]
b = [13, 9, -12, 20, 5]
c = [-5, -5, -6, -5, 0]
d = [-66, -47, -43, -74, 14]

n = len(d)
p = [0.0] * n
q = [0.0] * n

p[0] = -c[0] / b[0]
q[0] = d[0] / b[0]

for i in range(1, n):
    m = b[i] + a[i] * p[i - 1]
    p[i] = -c[i] / m
    q[i] = (d[i] - a[i] * q[i - 1]) / m

x = [0.0] * n
x[-1] = q[-1]

for i in range(n - 2, -1, -1):
    x[i] = p[i] * x[i + 1] + q[i]

for i in range(n):
    print(f"x{i + 1} = {x[i]:.6f}")
    