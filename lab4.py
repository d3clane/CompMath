import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

REF_NODES = np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
P = 4 

def quadrature_weights(nodes):
    weights = []
    for i, xi in enumerate(nodes):
        li = np.poly1d([1.0])
        for j, xj in enumerate(nodes):
            if i != j:
                li *= np.poly1d([1.0, -xj]) / (xi - xj)
        li_int = np.polyint(li)
        weights.append(li_int(1.0) - li_int(-1.0))
    return np.array(weights, dtype=float)


def integrate_on_uniform_grid(f, a, b, n, nodes, weights):
    h = (b - a) / n
    total = 0.0

    for j in range(n):
        left = a + j * h
        middle = left + h / 2.0
        x_local = middle + (h / 2.0) * nodes
        total += (h / 2.0) * np.dot(weights, f(x_local))

    return total


def integrate_composite(f, a, b, tol):
    weights = quadrature_weights(REF_NODES)

    n = 1
    i_h = integrate_on_uniform_grid(f, a, b, n, REF_NODES, weights)

    while True:
        n *= 2
        i_h2 = integrate_on_uniform_grid(f, a, b, n, REF_NODES, weights)
        runge = abs(i_h2 - i_h) / (2 ** P - 1)

        if runge < tol:
            return i_h2, n, runge

        i_h = i_h2


weights = quadrature_weights(REF_NODES)
print("Узлы на [-1, 1]:", REF_NODES)
print("Веса:", weights)
print("Ожидаемо должно получиться [1/4, 3/4, 3/4, 1/4]\n")

# тест
f = lambda x: np.cos(5.0 * x)
a, b = 0.0, 1.0
exact = np.sin(5.0) / 5.0

powers = np.arange(5, 32)
tols = 2.0 ** (-powers)
segments = []

print("Зависимость числа отрезков от tol:")
print("{:>12} {:>10} {:>14} {:>14}".format("tol", "n", "Runge", "|error|"))
for tol in tols:
    value, n, runge = integrate_composite(f, a, b, tol)
    error = abs(value - exact)
    segments.append(n)
    print(f"{tol:12.5e} {n:10d} {runge:14.5e} {error:14.5e}")

print("\nПроверка порядка по точной ошибке (должно быть близко к 4):")
prev_error = None
for k in range(0, 8):
    n = 2 ** k
    value = integrate_on_uniform_grid(f, a, b, n, REF_NODES, weights)
    error = abs(value - exact)
    if prev_error is None:
        print(f"n = {n:3d}, error = {error:.5e}")
    else:
        order = np.log2(prev_error / error)
        print(f"n = {n:3d}, error = {error:.5e}, observed order = {order:.5f}")
    prev_error = error


plt.figure(figsize=(7, 5))
plt.loglog(tols, segments, 'o-', label='число отрезков')
plt.loglog(
    tols,
    segments[-1] * (tols / tols[-1]) ** (-1 / 4),
    '--',
    label='наклон -1/4'
)

plt.xlabel('tol')
plt.ylabel('n')
plt.title('Составная квадратурная формула')

unique_n = sorted(set(segments))
plt.yticks(unique_n, [str(v) for v in unique_n])

ax = plt.gca()
ax.yaxis.set_major_locator(mticker.FixedLocator(unique_n))
ax.yaxis.set_major_formatter(mticker.FixedFormatter([str(v) for v in unique_n]))
ax.yaxis.set_minor_formatter(mticker.NullFormatter())

plt.grid(True, which='both')
plt.legend()
plt.tight_layout()
plt.savefig('lab4.png')
plt.close()

print("\nГрафик сохранён в файл lab4.png")

