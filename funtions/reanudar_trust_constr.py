"""
Reanudación exacta de scipy.optimize.minimize(method="trust-constr") (SciPy 1.17, método tr_interior_point con todas las
restricciones keep_feasible): guardar en cada iteración el estado completo y reanudar desde una iteración avanzada de modo
que la secuencia de iterados sea la misma que la de la corrida original (prueba de consistencia de la optimización).

Estado que no es el punto y que trust-constr no expone para reanudar:
  - La matriz BFGS de ∇²Ĵ y su marca de primera iteración. ScalarFunction la actualiza en cada punto nuevo que evalúa,
    también en los pasos rechazados: la primera actualización tras reanudar se corrige al último punto evaluado de la
    corrida original (en la reanudación, ScalarFunction parte del iterado aceptado).
  - μ y la tolerancia del subproblema de barrera: se pasan como initial_barrier_parameter / initial_barrier_tolerance.
  - El radio de confianza y la penalización del SQP. tr_interior_point los usa también al cambiar de subproblema
    (radio ← máx(Δ₀, 5Δ), penalización ← la inicial), así que Δ₀ y la penalización inicial siguen siendo las originales y
    solo el primer subproblema arranca con los valores guardados (primer_subproblema).
  - Las holguras no hace falta guardarlas: con keep_feasible, BarrierSubproblem las fija en −c(x₀) al construirse, el mismo
    valor que tenían en el iterado; los multiplicadores se recalculan en cada punto aceptado (equality_constrained_sqp).
"""
import contextlib

import numpy as np
from scipy.optimize import BFGS


class BFGSReanudable(BFGS):
    """BFGS de trust-constr (mismos valores por defecto que la interna) con estado legible y restaurable."""

    def __init__(self, B=None, primera=True, correccion=None):
        super().__init__()
        self._B0, self._primera0, self._corr = B, primera, correccion

    def initialize(self, n, approx_type):
        super().initialize(n, approx_type)
        if self._B0 is not None:
            self.B = np.array(self._B0, float)
            self.first_iteration = bool(self._primera0)

    def update(self, delta_x, delta_grad):
        if self._corr is not None:               # (x_k − x_último, g_k − g_último) de la corrida original
            dx, dg = self._corr
            self._corr = None
            delta_x, delta_grad = delta_x + dx, delta_grad + dg
        super().update(delta_x, delta_grad)


class Ultimo:
    """Último punto en que se evaluó el gradiente (en las variables que ve trust-constr): el x_prev de ScalarFunction."""

    def __init__(self, jac):
        self.jac, self.x, self.g = jac, None, None

    def __call__(self, x):
        g = self.jac(x)
        self.x, self.g = np.array(x, float), np.array(g, float)
        return g


def guardar_estado(ruta, xk, state, hess, ultimo, radio0, penalizacion0, maxiter, nit, **extra):
    """Estado al registrarse la iteración nit (acumulada) del callback de trust-constr, en un .npz."""
    np.savez(ruta, xi=np.asarray(xk, float), g=np.asarray(state.grad, float), B=np.asarray(hess.B, float),
             primera=bool(hess.first_iteration), xi_ultimo=ultimo.x, g_ultimo=ultimo.g, radio=float(state.tr_radius),
             penalizacion=float(state.constr_penalty), barrera=float(state.barrier_parameter),
             tolerancia=float(state.barrier_tolerance), radio0=float(radio0), penalizacion0=float(penalizacion0),
             maxiter=int(maxiter), nit=int(nit), **extra)


def preparar_reanudacion(ruta):
    """Lee un estado guardado: punto, BFGS, opciones de trust-constr y valores del primer subproblema."""
    e = np.load(ruta)
    hess = BFGSReanudable(B=e["B"], primera=bool(e["primera"]),
                          correccion=(e["xi"] - e["xi_ultimo"], e["g"] - e["g_ultimo"]))
    nit = int(e["nit"])
    opciones = dict(initial_barrier_parameter=float(e["barrera"]), initial_barrier_tolerance=float(e["tolerancia"]),
                    initial_tr_radius=float(e["radio0"]), initial_constr_penalty=float(e["penalizacion0"]),
                    maxiter=int(e["maxiter"]) - (nit - 1))
    return dict(xi=np.array(e["xi"], float), hess=hess, opciones=opciones, nit=nit,
                primer=(float(e["penalizacion"]), float(e["radio"])), datos=e)


@contextlib.contextmanager
def primer_subproblema(penalizacion, radio):
    """El primer equality_constrained_sqp de tr_interior_point arranca con la penalización y el radio guardados; los
    siguientes, con los de tr_interior_point (penalización inicial y máx(Δ₀, 5Δ))."""
    import scipy.optimize._trustregion_constr.tr_interior_point as tip
    original, primera = tip.equality_constrained_sqp, [True]

    def sqp(*args, **kw):
        if primera[0]:
            primera[0] = False
            args = list(args)
            args[10], args[11] = penalizacion, radio     # initial_penalty, initial_trust_radius
        return original(*args, **kw)

    tip.equality_constrained_sqp = sqp
    try:
        yield
    finally:
        tip.equality_constrained_sqp = original
