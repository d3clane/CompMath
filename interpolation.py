import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad


def scalar_product(f, g, w):
    return quad(lambda x: f(x) * g(x) * w(x), -1.0, 1.0)[0]


def find_coefficients(f, w, basis):
    n = len(basis)
    a = np.zeros((n, n))
    b = np.zeros(n)

    for i in range(n):
        b[i] = scalar_product(f, basis[i], w)
        for j in range(n):
            a[i, j] = scalar_product(basis[j], basis[i], w)

    return np.linalg.solve(a, b)


def approximation_value(x, c, basis):
    s = 0.0
    for k in range(len(c)):
        s += c[k] * basis[k](x)
    return s


def plot_result(f, c, basis, title):
    x = np.linspace(-1.0, 1.0, 400)
    y_f = [f(t) for t in x]
    y_approx = [approximation_value(t, c, basis) for t in x]
    y_diff = [y_f[i] - y_approx[i] for i in range(len(x))]

    plt.figure()
    plt.plot(x, y_f, label="f(x)")
    plt.plot(x, y_approx, label="approximation")
    plt.title(title)
    plt.legend()

    plt.figure()
    plt.plot(x, y_diff, label="f(x) - approximation")
    plt.title(f"{title}: difference")
    plt.legend()

f = lambda x: np.exp(x)
w = lambda x: 1.0 + x * x

basis_sets = [
    ("Набор 1: {1, x, x^2}", [lambda x: 1.0, lambda x: x, lambda x: x * x]),
    (
        "Набор 2: {1, x, x^2, x^3}",
        [lambda x: 1.0, lambda x: x, lambda x: x * x, lambda x: x * x * x],
    ),
]

for title, basis in basis_sets:
    c = find_coefficients(f, w, basis)
    print(title)
    for i, value in enumerate(c):
        print(f"c{i} = {value}")
    print()
    plot_result(f, c, basis, title)

plt.show()
