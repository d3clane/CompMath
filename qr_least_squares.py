import numpy as np

# типо не встроенное умножение матриц, я не понял можно ли 
# умножать вектора с помощью dot (это же частный случай перемножения матриц)
def dot_product(u: np.ndarray, v: np.ndarray) -> float:
    s = 0.0
    for i in range(u.shape[0]):
        s += u[i] * v[i]
    return s


def assertNonZero(value: float) -> None:
    if abs(value) <= 1e-12:
        raise ValueError("Почти ноль")


def solve_via_back_substitution(R: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = R.shape[0]
    x = np.zeros(n, dtype=float)

    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += R[i, j] * x[j]

        assertNonZero(R[i, i])
        x[i] = (y[i] - s) / R[i, i]

    return x


def qr_decompose(A: np.ndarray):
    m, n = A.shape

    if m < n:
        raise ValueError("m меньше n")

    Q = np.zeros((m, n), dtype=float)
    R = np.zeros((n, n), dtype=float)

    for k in range(n):
        v = A[:, k].copy()

        for i in range(k):
            R[i, k] = dot_product(Q[:, i], v)
            v = v - R[i, k] * Q[:, i]

        R[k, k] = np.sqrt(dot_product(v, v))
        assertNonZero(R[k, k])

        Q[:, k] = v / R[k, k]

    return Q, R


def solve_via_qr_least_squares(A: np.ndarray, b: np.ndarray):
    if b.shape[0] != A.shape[0]:
        raise ValueError("Размер b не согласован для умножения")

    Q, R = qr_decompose(A)
    y = Q.T @ b
    x = solve_via_back_substitution(R, y)

    return Q, R, x


def main():
    # a
    A1 = np.array(
        [
            [3.7, -1.2, 4.1],
            [0.5, 2.8, -3.3],
            [1.9, -0.4, 2.2],
        ]
    )
    b1 = np.array([7.4, -1.1, 3.8])

    Q1, R1, x1 = solve_via_qr_least_squares(A1, b1)
    x1_ref = np.linalg.solve(A1, b1)
    err1 = np.linalg.norm(x1 - x1_ref)

    # b
    A2 = np.array(
        [
            [2.3, -1.7, 0.9],
            [-0.8, 3.5, 1.4],
            [4.2, 0.6, -2.1],
            [1.1, -3.3, 2.7],
            [0.4, 2.2, 3.9],
        ]
    )
    b2 = np.array([0.7, -2.4, 5.1, 1.8, 3.3])

    Q2, R2, x2 = solve_via_qr_least_squares(A2, b2)
    x2_ref, *_ = np.linalg.lstsq(A2, b2, rcond=None)
    err2 = np.linalg.norm(x2 - x2_ref)

    print("(a)")
    print("||x_qr - x_solve||_2 =", err1)
    print("Q: \n", Q1)
    print("R: \n", R1)
    print("QR: \n", Q1 @ R1)
    print("||A - QR||_2 =", np.linalg.norm(A1 - Q1 @ R1))
    print()

    print("(b)")
    print("||x_qr - x_lstsq||_2 =", err2)
    print("Q: \n", Q2)
    print("R: \n", R2)
    print("QR: \n", Q2 @ R2)
    print("||A - QR||_2 =", np.linalg.norm(A2 - Q2 @ R2))
    print()

if __name__ == "__main__":
    main()
