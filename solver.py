import time
import numpy as np
import matplotlib.pyplot as plt


def solve_iterative(A, b, max_iter, tol, isDescent):
    x = np.zeros(len(b))
    r = A @ x - b
    residuals = []

    for _ in range(max_iter):
        if np.linalg.norm(r) < tol:
            break

        Ar = A @ r

        if isDescent:
            tau = (r @ r) / (Ar @ r)
            x = x - tau * r
            r = A @ x - b
        else:
            tau = (Ar @ r) / (Ar @ Ar)
            x = x - tau * r
            r = r - tau * Ar

        residuals.append(np.linalg.norm(r))

    return x, residuals


np.random.seed(42)

n = 3000
max_iter = 5000
tol = 1e-8

M = np.random.randn(n, n)
A = M.T @ M + n * np.eye(n)

x_true = np.random.randn(n)
b = A @ x_true

start = time.perf_counter()
x_exact = np.linalg.solve(A, b)
time_exact = time.perf_counter() - start

start = time.perf_counter()
x1, res1 = solve_iterative(A, b, max_iter, tol, True)
time1 = time.perf_counter() - start

start = time.perf_counter()
x2, res2 = solve_iterative(A, b, max_iter, tol, False)
time2 = time.perf_counter() - start

print("Метод наискорейшего спуска")
print("Число итераций:", len(res1))
print("Ошибка:", np.linalg.norm(x1 - x_exact))
print("Время точного решения:", time_exact)
print("Время работы метода:", time1)
print()

print("Метод минимальных невязок")
print("Число итераций:", len(res2))
print("Ошибка:", np.linalg.norm(x2 - x_exact))
print("Время точного решения:", time_exact)
print("Время работы метода:", time2)

plt.figure(figsize=(10, 6))
plt.plot(np.arange(1, len(res1) + 1), np.log(res1), label="Наискорейший спуск")
plt.plot(np.arange(1, len(res2) + 1), np.log(res2), label="Минимальные невязки")
plt.xlabel("Номер итерации")
plt.ylabel("ln ||r_k||")
plt.title("Логарифм невязки от номера итерации")
plt.grid()
plt.legend()
plt.show()