"""
Prueba de funtions/reanudar_trust_constr.py: una optimización trust-constr con la misma estructura que la del acuífero
(cotas y restricciones lineales acopladas tipo tanque, todas keep_feasible, BFGS, gtol y xtol de optimize_fenicsx) sobre
un funcional no convexo barato; se corre completa guardando el estado de cada iteración y se reanuda desde varias
iteraciones: la secuencia reanudada tiene que coincidir con la original. También una corrida con un tope de iteraciones
más corto, continuada desde su último estado con el tope de la original (seguir hasta χ < tol sin repetir lo hecho).

    python -m tests.test_reanudar_trust_constr        # fenics_env o cualquiera con scipy 1.17
"""
import os
import sys
import tempfile

import numpy as np
from scipy.optimize import minimize, Bounds, LinearConstraint

CODIGO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CODIGO not in sys.path:
    sys.path.insert(0, CODIGO)
from funtions.reanudar_trust_constr import (BFGSReanudable, Ultimo, guardar_estado, preparar_reanudacion,
                                            primer_subproblema)

N, MAXITER = 13, 70
rng = np.random.default_rng(7)
M = rng.standard_normal((N, N)); H0 = M @ M.T / N + np.eye(N)
c = rng.standard_normal(N)


def f(x):
    return 0.5 * x @ H0 @ x + c @ x + 0.3 * np.sum(np.sin(3 * x)) + 0.05 * np.sum(x ** 4)


def g(x):
    return H0 @ x + c + 0.9 * np.cos(3 * x) + 0.2 * x ** 3


# «tanque»: sumas acumuladas de los 12 primeros con cotas, como 0 ≤ S_n ≤ S_max
L = np.tril(np.ones((N - 1, N - 1)))
A = np.hstack([L, np.zeros((N - 1, 1))])
lin = [LinearConstraint(A, -0.4 * np.arange(1, N), 0.5 + 0.1 * np.arange(1, N), keep_feasible=True)]
bounds = Bounds(np.full(N, -1.0), np.full(N, 1.0), keep_feasible=True)
x0 = np.r_[np.full(N - 1, 0.02), 0.3]


def correr(xi0, hess, opciones, primer=None, guardar=None, previas=0):
    tray = []
    ult = Ultimo(g)

    def cb(xk, state):
        k = state.nit + previas
        tray.append((k, np.array(xk), float(state.fun)))
        if guardar:
            guardar_estado(os.path.join(guardar, f"it{k:03d}.npz"), xk, state, hess, ult, 1.0, 1.0, opts["maxiter"] + previas, k)
        return False
    opts = dict(maxiter=MAXITER, gtol=1e-12, xtol=1e-8)
    opts.update(opciones)
    with (primer_subproblema(*primer) if primer else _nada()):
        minimize(f, xi0, jac=ult, hess=hess, method="trust-constr", bounds=bounds, constraints=lin, callback=cb,
                 options=opts)
    return tray


class _nada:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main():
    d = tempfile.mkdtemp(prefix="reanudar_")
    orig = correr(x0, BFGSReanudable(), {}, guardar=d)
    print(f"original: {len(orig)} iteraciones, f final {orig[-1][2]:.10f}")
    peor = 0.0
    for k in (3, 10, 20, 35, 50):
        if k > len(orig):
            continue
        r = preparar_reanudacion(os.path.join(d, f"it{k:03d}.npz"))
        re = correr(r["xi"], r["hess"], r["opciones"], primer=r["primer"], previas=k - 1)
        ref = {kk: x for kk, x, _ in orig}
        dif = max(np.max(np.abs(x - ref[kk])) for kk, x, _ in re if kk in ref)
        peor = max(peor, dif)
        print(f"reanudada desde {k:2d}: {len(re)} iteraciones (hasta la {re[-1][0]}, original hasta la {orig[-1][0]}), "
              f"máx |x − x_original| = {dif:.2e}")
    # corrida con tope 30 continuada desde su último estado con el tope acumulado de la original
    dc = tempfile.mkdtemp(prefix="reanudar_corta_")
    corta = correr(x0, BFGSReanudable(), {"maxiter": 30}, guardar=dc)
    k = corta[-1][0]
    r = preparar_reanudacion(os.path.join(dc, f"it{k:03d}.npz"))
    r["opciones"]["maxiter"] = MAXITER - (k - 1)
    re = correr(r["xi"], r["hess"], r["opciones"], primer=r["primer"], previas=k - 1)
    ref = {kk: x for kk, x, _ in orig}
    dif = max(np.max(np.abs(x - ref[kk])) for kk, x, _ in corta + re if kk in ref)
    peor = max(peor, dif)
    print(f"tope 30 y continuación desde la {k}: hasta la {re[-1][0]} (original hasta la {orig[-1][0]}), "
          f"máx |x − x_original| = {dif:.2e}")
    print("OK" if peor < 1e-10 else "FALLA", f"(peor diferencia {peor:.2e})")
    return peor < 1e-10


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
