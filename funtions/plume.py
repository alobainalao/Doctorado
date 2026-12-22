"""
Streamline de la pluma del contaminante.

Integra la trayectoria real del contaminante desde fnte hasta la frontera
izquierda (outlet) usando el campo de velocidades Darcy U del pkl de
preproceso BFR con integración RK4.

La streamline cubre fnte → pozo → outlet (frontera izquierda), de modo que
la función de espaciado pueda refinar toda la zona de contaminación.
El resultado se cachea en data/input/plume_streamline.npy.
"""
import os
import numpy as np

_CACHE_PATH = "data/input/plume_streamline.npy"


def _rk4_step(pt, ds, interp_u, interp_v):
    def unit_vel(p):
        ux = float(interp_u([p])[0])
        uz = float(interp_v([p])[0])
        spd = np.hypot(ux, uz)
        if spd < 1e-14:
            return None
        return np.array([ux / spd, uz / spd])

    k1 = unit_vel(pt)
    if k1 is None:
        return None
    k2 = unit_vel(pt + 0.5 * ds * k1)
    if k2 is None:
        k2 = k1
    k3 = unit_vel(pt + 0.5 * ds * k2)
    if k3 is None:
        k3 = k2
    k4 = unit_vel(pt + ds * k3)
    if k4 is None:
        k4 = k3
    return pt + (ds / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def compute_plume_streamline(pkl_path, ds=30.0, n_steps=5000, ruta=_CACHE_PATH):
    """
    Integra la streamline desde fnte hasta la frontera izquierda (outlet)
    con RK4 sobre el campo de velocidades Darcy U[0] del pkl.

    La trayectoria pasa a través de la vecindad del pozo y continúa hasta
    que sale por la frontera izquierda del dominio.

    Sólo se interpola con los nodos del dominio (los fantasmas quedan fuera y
    su velocidad es extrapolada).  `ruta` es el archivo de caché.

    Devuelve array (M, 2) o None si el pkl no existe.
    """
    from scipy.interpolate import LinearNDInterpolator
    from funtions.runtime import RUNTIME
    import pickle

    if not os.path.exists(pkl_path):
        return None

    p = RUNTIME.get()
    fnte = np.asarray(p.fnte, float)
    vert = np.asarray(p.vert, float)
    x_outlet = vert[:, 0].min()   # frontera izquierda del dominio

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    fantasmas = np.concatenate([np.asarray(v, int) for k, v in data["groups"].items()
                                if k.startswith("ghosts")] or [np.zeros(0, int)])
    dominio = np.setdiff1d(np.arange(len(data["nodes"])), fantasmas)
    nodes = data["nodes"][dominio]
    U0 = data["U"][0][dominio]

    interp_u = LinearNDInterpolator(nodes, U0[:, 0], fill_value=0.0)
    interp_v = LinearNDInterpolator(nodes, U0[:, 1], fill_value=0.0)

    pts = [fnte.copy()]
    pt = fnte.copy()

    for _ in range(n_steps):
        new_pt = _rk4_step(pt, ds, interp_u, interp_v)
        if new_pt is None:
            break
        pts.append(new_pt.copy())
        pt = new_pt
        # Parar al alcanzar la frontera izquierda
        if pt[0] <= x_outlet + ds:
            break

    streamline = np.array(pts)

    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    np.save(ruta, streamline)
    print(f"[plume] streamline calculada: {len(streamline)} puntos "
          f"({streamline[0]} → {streamline[-1]}) → {ruta}")
    return streamline




def get_plume_streamline(pkl_path=None):
    """Devuelve la streamline cacheada o la calcula."""
    if os.path.exists(_CACHE_PATH):
        return np.load(_CACHE_PATH)

    if pkl_path is None:
        from funtions.runtime import RUNTIME
        p = RUNTIME.get()
        pkl_path = f"data/input/bfr/{p.domain}/adr/preproceso.pkl"

    return compute_plume_streamline(pkl_path)
