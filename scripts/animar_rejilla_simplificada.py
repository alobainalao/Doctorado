#!/usr/bin/env python
"""
animar_rejilla_simplificada.py  <campos|adjuntos>  [etiqueta]  [destino]

Rejilla 3 × 2 en video para la versión simplificada del avance 3 (láminas de campos y de adjuntos), con el procedimiento de
las rejillas de antes (scripts/animate_grid.py en e800350): cada panel es la interpolación lineal del campo P1 a una rejilla
regular, pintada con imshow y recortada al pentágono del dominio; ejes sin marcas; la figura tiene la relación de aspecto del
dominio; las paletas son las de view/plot.py:get_colormaps; las flechas de u, las de experimentos/animar.py. Un solo video
para todos los paneles, así que van sincronizados.

  campos:   h | |u| con flechas ; C_m | C_im,1 ; C_im,2 | C_im,3    (barras: h, |u| y una común a las cuatro C)
  adjuntos: ψ_h | −ψ_C ; −ψ_im,1 | −ψ_im,2 ; −ψ_im,3 | barras

Datos: data/output/simplificada_h2/<etiqueta>.npz de scripts/exportar_simplificada.py campos <etiqueta> … --adjunto (un
cuadro cada 2 pasos; adjuntos: cada campo entre su máximo |ψ|, escala log simétrica). Entre cuadros guardados se interpola
linealmente en el tiempo: el video avanza a 40 h de simulación por segundo (30 días en 18 s); los adjuntos corren de T hacia 0,
como se resuelven. Dos versiones por lámina, con el fondo y el color del texto de cada tema de la presentación (claro: negro
sobre #FAFBFC; oscuro: rojo sobre #0B1724).

etiqueta = avance3 (pedido del usuario del 30-nov-2026): los datos y las escalas de las rejillas 3 × 3 del avance 3 (láminas
12–14 y 23–25, scripts/animate_grid_3col.py), es decir, la corrida estándar del modelo por bloques con elementos finitos en la
malla con conos (caudal de referencia 0.3 m²/s, z_p = −700 m, Δt = 5 h, los 144 pasos guardados). Estado:
experimentos/MC_malla_conos/MC2_mrmt_block/fenicsx/simulation_results.npz (el de grid_directo); adjuntos:
fenicsx/data/real/mrmt_block/comparison/adjoint_results.npz (el del 13-nov, con ψ_im, de donde salieron los videos adj_Ci;
ψ_h y ψ_C coinciden con los de grid_runs). Mismas escalas que esos videos: h de 305 a 309 m, |u| de 4·10⁻¹² a 4.5·10⁻⁴ m/s,
C y C_im de 0 a 7.6·10⁻¹¹ kg/m³; ψ_h YlOrRd en potencia 0.35 y −ψ_C, −ψ_im,r magma_r logarítmica de 4 décadas, cada uno con el
tope de su video (percentil 99.9 sobre los casos del avance 3, topes_avance3). Se interpola con la triangulación de Delaunay de
los nodos (la de LinearNDInterpolator en animate_grid_3col.py) y las flechas son las de esos videos (u guardada, 45 × 14).

Salida: <destino>/<campos|adjuntos>_<claro|oscuro>.mp4 (por omisión data/output/simplificada_h2/videos).
"""
import copy
import json
import os
import sys

_CODIGO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CODIGO not in sys.path:
    sys.path.insert(0, _CODIGO)

import numpy as np
import scipy.sparse as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter
from matplotlib.colors import LogNorm, Normalize, PowerNorm, SymLogNorm
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FixedFormatter, FormatStrFormatter, FuncFormatter
from scipy.spatial import Delaunay

from view.plot import get_colormaps

modo = sys.argv[1] if len(sys.argv) > 1 else "campos"
etiqueta = sys.argv[2] if len(sys.argv) > 2 else "inicial"
DIR_SIM = os.path.join(_CODIGO, "data", "output", "simplificada_h2")
destino = sys.argv[3] if len(sys.argv) > 3 else os.path.join(DIR_SIM, "videos")
CONFIG = os.path.join(_CODIGO, "config", "nitrato_vscale_malla_eje_g1_prom_h2.json")

# ── Datos del avance 3 (etiqueta avance3) ────────────────────────────────────
_OUT = os.path.join(_CODIGO, "data", "output")
EST_A3 = os.path.join(_OUT, "experimentos", "MC_malla_conos", "MC2_mrmt_block", "fenicsx", "simulation_results.npz")
ADJ_A3 = os.path.join(_OUT, "fenicsx", "data", "real", "mrmt_block", "comparison", "adjoint_results.npz")
ZP_A3 = -700.0                                         # config/geometry.py: pozo de la corrida estándar

# ── Dominio físico (animate_grid.py) ────────────────────────────────────────
XMIN, XMAX, ZMIN, ZMAX = 816.0, 10755.0, -2690.5, 250.5
DA = (XMAX - XMIN) / (ZMAX - ZMIN)                     # 3.3795
DOMINIO = np.array([[816, -2690.5], [4354, -1757.5], [10755, -768.5], [10755, 250.5], [816, 250.5]])
NX = 800
NZ = round(NX / DA)
# centros de píxel (con los bordes exactos, algunos puntos de Γ quedaban fuera de todo triángulo y el borde salía punteado)
XI, ZI = np.meshgrid(XMIN + (np.arange(NX) + 0.5) * (XMAX - XMIN) / NX, ZMIN + (np.arange(NZ) + 0.5) * (ZMAX - ZMIN) / NZ)
QX, QZ = 40, 13                                        # flechas: la rejilla de los videos (experimentos/animar.py)
X_POZO, FUENTE = 3700.0, (9116.0, 109.0)               # config/parameters.py: pozo[0] y fnte de la configuración
TAU_H = (4.2, 5.6, 13.9)                               # η_r R L²/D_eff,r de la configuración
HPS, FPS = 40.0, 16                                    # horas de simulación por segundo de video, cuadros por segundo

TEMAS = {"claro": dict(fondo="#FAFBFC", texto="#000000"), "oscuro": dict(fondo="#0B1724", texto="#FF5C5C")}


def matriz_interp(tri, px, pz):
    """Pesos baricéntricos (sparse, n_puntos × n_nodos) del triángulo P1 que contiene cada punto; fila vacía fuera."""
    it = tri.get_trifinder()(px, pz)
    dentro = np.flatnonzero(it >= 0)
    T = tri.triangles[it[dentro]]
    x, z = tri.x[T], tri.y[T]
    det = (x[:, 1] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (z[:, 1] - z[:, 0])
    l1 = ((px[dentro] - x[:, 0]) * (z[:, 2] - z[:, 0]) - (x[:, 2] - x[:, 0]) * (pz[dentro] - z[:, 0])) / det
    l2 = ((x[:, 1] - x[:, 0]) * (pz[dentro] - z[:, 0]) - (px[dentro] - x[:, 0]) * (z[:, 1] - z[:, 0])) / det
    W = np.column_stack([1 - l1 - l2, l1, l2])
    M = sp.csr_matrix((W.ravel(), (np.repeat(dentro, 3), T.ravel())), shape=(len(px), len(tri.x)))
    return M, it < 0, it


def matriz_delaunay(nodos, px, pz):
    """Pesos baricéntricos en la triangulación de Delaunay de los nodos, la de LinearNDInterpolator (animate_grid_3col.py);
    fila vacía fuera de la envolvente convexa."""
    dl = Delaunay(nodos)
    P = np.column_stack([px, pz])
    s = dl.find_simplex(P)
    dentro = np.flatnonzero(s >= 0)
    Tr = dl.transform[s[dentro]]
    b = np.einsum("nij,nj->ni", Tr[:, :2], P[dentro] - Tr[:, 2])
    W = np.column_stack([b, 1.0 - b.sum(axis=1)])
    M = sp.csr_matrix((W.ravel(), (np.repeat(dentro, 3), dl.simplices[s[dentro]].ravel())), shape=(len(px), len(nodos)))
    return M, s < 0


def topes_avance3():
    """Topes de las escalas de los adjuntos en los videos del avance 3 (animate_grid_3col.py, una escala para BFR y FEniCS):
    máximo, sobre los casos de cada video, del percentil 99.9 de f en todos los pasos (f = ψ_h, −ψ_C, −ψ_im,r). adj_H y adj_C
    salieron de experimentos/MC_malla_conos/grid_runs (seis casos), adj_Ci de grid_main_conos (MRMT semi y bloque, dos códigos).
    Se guardan en simplificada_h2/topes_avance3.json para no releer los diez archivos cada vez."""
    cache = os.path.join(DIR_SIM, "topes_avance3.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    gr = os.path.join(_OUT, "experimentos", "MC_malla_conos", "grid_runs")
    fs = {"psi_H": [], "psi_C": []}
    for m in ("adr", "mrmt_semi", "mrmt_block"):
        for b in ("bfr", "fenicsx"):
            z = np.load(os.path.join(gr, m, b, "adjoint_results.npz"), allow_pickle=True)
            for k in fs:
                f = np.asarray(z[k], float)
                f = f[:, 0] if b == "bfr" else f
                fs[k].append(f if k == "psi_H" else -f)
    tp = {}
    for k, lst in fs.items():
        nt = min(f.shape[0] for f in lst)
        tp[k] = max(float(np.nanpercentile(f[:nt], 99.9)) for f in lst)
    del fs
    for r in range(3):
        lst = [-np.asarray(np.load(os.path.join(_OUT, b, "data", "real", m, "comparison", "adjoint_results.npz"),
                                   allow_pickle=True)["psi_Ci"], float)[r]
               for m in ("mrmt_semi", "mrmt_block") for b in ("bfr", "fenicsx")]
        nt = min(f.shape[0] for f in lst)
        tp[f"psi_Ci{r}"] = max(float(np.nanpercentile(f[:nt], 99.9)) for f in lst)
    os.makedirs(DIR_SIM, exist_ok=True)
    json.dump(tp, open(cache, "w"), indent=1)
    return tp


def potencia10(v, dig=0):
    """1.5·10⁻⁴ (texto con superíndices)."""
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    m = v / 10.0 ** e
    sup = str(e).replace("-", "⁻").translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m:.{dig}f}·10{sup}"


def tiempos(t_h, adjunto):
    """Instantes uniformes del video entre el primer y el último cuadro guardado, y para cada uno (k, a) tales que
    campo = (1 − a)·F_k + a·F_{k+1}. Los adjuntos van de T hacia el primer cuadro."""
    n = int(round((t_h[-1] - t_h[0]) / HPS * FPS)) + 1
    ts = np.linspace(t_h[0], t_h[-1], n)
    if adjunto:
        ts = ts[::-1]
    k = np.clip(np.searchsorted(t_h, ts, side="right") - 1, 0, len(t_h) - 2)
    a = (ts - t_h[k]) / (t_h[k + 1] - t_h[k])
    return ts, k, a


def panel(F, rot, norma, cmap, M, fuera, piso=None):
    """Un panel: campo (n_cuadros × n_nodos), rótulo, norma y paleta, matriz de interpolación a la rejilla y su máscara;
    piso: valor mínimo que se pinta (escala log: lo menor, ceros y negativos incluidos, va al color del extremo bajo)."""
    return dict(F=F, rot=rot, norma=norma, cmap=cmap, M=M, fuera=fuera.reshape(NZ, NX), piso=piso)


def datos_inicial(adj, cmap_main, cmap_h):
    """Paneles, barras y flechas del .npz de exportar_simplificada.py (control de la optimización)."""
    z = np.load(os.path.join(DIR_SIM, f"{etiqueta}.npz"), allow_pickle=True)
    tri = mtri.Triangulation(z["xy"][:, 0], z["xy"][:, 1], z["tri"])
    Mg, fuera, _ = matriz_interp(tri, XI.ravel(), ZI.ravel())
    t_h, zp = np.asarray(z["t_h"], float), float(z["x"][-1])
    mgL = float(z["f"]) * 1000.0
    d = dict(t_h=t_h, zp=zp, flechas=None)
    if not adj:
        U = z["U"] * 86400.0
        C = [z["C"] * mgL] + [z["Cim"][r] * mgL for r in range(3)]
        cmax = max(float(c.max()) for c in C)
        nH = Normalize(float(np.floor(z["H"].min())), float(np.ceil(z["H"].max())))
        # |u|: escala de las rejillas de la versión ampliada (animate_grid_3col.py, «V»: lineal de 0 a 4.5·10⁻⁴ m/s = 38.9 m/día,
        # satura junto al pozo y en la capa superior); REJILLA_U=log:a:b la cambia a logarítmica de a a b m/día (prueba).
        _ru = os.environ.get("REJILLA_U", "lin:0:38.88").split(":")
        nU = LogNorm(float(_ru[1]), float(_ru[2])) if _ru[0] == "log" else Normalize(float(_ru[1]), float(_ru[2]))
        nC = Normalize(0.0, cmax)
        d["paneles"] = [panel(z["H"], r"$h$", nH, cmap_main, Mg, fuera), panel(U, r"$|\mathbf{u}|$", nU, cmap_main, Mg, fuera),
                        panel(C[0], r"$C_m$ (móvil)", nC, cmap_h, Mg, fuera)] + \
                       [panel(C[r + 1], rf"$C_{{\mathrm{{im}},{r + 1}}}$ ($\tau$ = {TAU_H[r]} h)", nC, cmap_h, Mg, fuera) for r in range(3)]
        d["barras"] = [(nH, cmap_main, "Carga hidráulica $h$ [m]", np.arange(nH.vmin, nH.vmax + 0.5, 1.0), FormatStrFormatter("%.0f")),
                       (nU, cmap_main, r"Velocidad de Darcy $|\mathbf{u}|$ [m/día] y dirección de $\mathbf{u}$", None, None),
                       (nC, cmap_h, "Concentración de nitrato [mg/L]: móvil e inmóviles en la misma escala", None, None)]

        # flechas de u: dirección de u = −K_z(α²∂x h, ∂z h) con el gradiente P1 del triángulo de cada punto
        qx, qz = np.meshgrid(np.linspace(XMIN, XMAX, QX), np.linspace(ZMIN, ZMAX, QZ))
        qx, qz = qx.ravel(), qz.ravel()
        dentro = MplPath(DOMINIO).contains_points(np.column_stack([qx, qz]))
        _, _, itq = matriz_interp(tri, qx, qz)
        dentro &= itq >= 0
        qx, qz, Tq = qx[dentro], qz[dentro], z["tri"][itq[dentro]]
        xy, a2 = z["xy"], float(json.load(open(CONFIG)).get("alpha", 2.0)) ** 2
        e1, e2 = xy[Tq[:, 1]] - xy[Tq[:, 0]], xy[Tq[:, 2]] - xy[Tq[:, 0]]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        H = z["H"]

        def flechas(k, a):
            h = (1 - a) * H[k] + a * H[k + 1]
            d1, d2 = h[Tq[:, 1]] - h[Tq[:, 0]], h[Tq[:, 2]] - h[Tq[:, 0]]
            ux = -a2 * (d1 * e2[:, 1] - d2 * e1[:, 1]) / det
            uz = -(d2 * e1[:, 0] - d1 * e2[:, 0]) / det
            m = np.maximum(np.hypot(ux, uz), 1e-30)
            return ux / m, uz / m
        d["flechas"] = (qx, qz, flechas, dict(scale=50, width=0.0015, alpha=0.7))
    else:
        nA = SymLogNorm(linthresh=0.01, vmin=-1.0, vmax=1.0, base=10)

        def norm1(f):
            return f / max(float(np.max(np.abs(f))), 1e-300)
        d["paneles"] = [panel(norm1(z["psiH"]), r"$\psi_h$", nA, cmap_main, Mg, fuera),
                        panel(norm1(-z["psiC"]), r"$-\psi_C$ (móvil)", nA, cmap_main, Mg, fuera)] + \
                       [panel(norm1(-z["psiIm"][r]), rf"$-\psi_{{\mathrm{{im}},{r + 1}}}$ ($\tau$ = {TAU_H[r]} h)", nA, cmap_main, Mg, fuera)
                        for r in range(3)]
        d["barras"] = [(nA, cmap_main, r"$\psi\,/\,\max|\psi|$ de cada campo (escala logarítmica simétrica)", [-1, -0.1, -0.01, 0, 0.01, 0.1, 1],
                        FixedFormatter(["−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1"]))]
    return d


def datos_avance3(adj, cmap_main, cmap_h):
    """Paneles, barras y flechas con los datos y las escalas de las rejillas del avance 3 (ver el encabezado)."""
    px, pz = XI.ravel(), ZI.ravel()
    if not adj:
        z = np.load(EST_A3, allow_pickle=True)
        nod = np.asarray(z["nodes"], float)
        M, fu = matriz_delaunay(nod, px, pz)
        MQ, fuQ = matriz_delaunay(np.asarray(z["nodes_Q"], float), px, pz)      # C_im en los grados de libertad de Q (P2)
        H, C, Cim, U = (np.asarray(z[k], float) for k in ("H", "C", "C_im", "U"))
        nt = H.shape[0]
        nH, nU, nC = Normalize(305.0, 309.0), Normalize(4e-12, 4.5e-4), Normalize(0.0, 7.6e-11)
        d = dict(t_h=float(z["dt"]) * (np.arange(nt) + 1) / 3600.0, zp=ZP_A3)   # se guarda después de cada paso
        d["paneles"] = [panel(H[:, 0], r"$h$", nH, cmap_main, M, fu),
                        panel(np.linalg.norm(U, axis=-1), r"$|\mathbf{u}|$", nU, cmap_main, M, fu),
                        panel(C[:, 0], r"$C_m$ (móvil)", nC, cmap_h, M, fu)] + \
                       [panel(Cim[:, r], rf"$C_{{\mathrm{{im}},{r + 1}}}$ ($\tau$ = {TAU_H[r]} h)", nC, cmap_h, MQ, fuQ) for r in range(3)]
        d["barras"] = [(nH, cmap_main, "Carga hidráulica $h$ [m]", np.arange(305, 310), FormatStrFormatter("%.0f")),
                       (nU, cmap_main, r"Velocidad de Darcy $|\mathbf{u}|$ [m/s] y dirección de $\mathbf{u}$", [4e-12, 1e-4, 2e-4, 3e-4, 4e-4],
                        FuncFormatter(lambda v, _: "0" if v < 1e-9 else potencia10(v))),
                       (nC, cmap_h, "Concentración $C$ [kg/m³, unidades del modelo; tope 7.6·10⁻¹¹]: móvil e inmóviles en la misma escala",
                        [0, 2e-11, 4e-11, 6e-11], FuncFormatter(lambda v, _: potencia10(v)))]
        # flechas de los videos del avance 3: dirección de la u guardada en una rejilla de 45 × 14 puntos dentro del dominio
        qx, qz = np.meshgrid(np.linspace(XMIN, XMAX, 45), np.linspace(ZMIN, ZMAX, 14))
        qx, qz = qx.ravel(), qz.ravel()
        dentro = MplPath(DOMINIO).contains_points(np.column_stack([qx, qz]))
        Mq, fq = matriz_delaunay(nod, qx[dentro], qz[dentro])
        qx, qz, Mq = qx[dentro][~fq], qz[dentro][~fq], Mq[~fq]

        def flechas(k, a):
            u = (1 - a) * U[k] + a * U[k + 1]
            ux, uz = Mq @ u[:, 0], Mq @ u[:, 1]
            m = np.maximum(np.hypot(ux, uz), 1e-30)
            return ux / m, uz / m
        d["flechas"] = (qx, qz, flechas, dict(scale=42, width=0.0022, alpha=0.65))
        return d
    z = np.load(ADJ_A3, allow_pickle=True)
    tp = topes_avance3()
    MG, fuG = matriz_delaunay(np.asarray(z["nodes_G"], float), px, pz)
    MQ, fuQ = matriz_delaunay(np.asarray(z["nodes_Q"], float), px, pz)
    psiH, psiC, psiIm = (np.asarray(z[k], float) for k in ("psi_H", "psi_C", "psi_Ci"))
    nt = psiH.shape[0]
    adj_cm = matplotlib.colormaps["YlOrRd"]
    nPH = PowerNorm(0.35, vmin=0.0, vmax=tp["psi_H"])

    def nlog(tope):
        return LogNorm(vmin=tope * 1e-4, vmax=tope)
    d = dict(t_h=float(z["dt"]) * (np.arange(nt) + 1) / 3600.0, zp=ZP_A3, flechas=None)
    d["paneles"] = [panel(psiH, r"$\psi_h$", nPH, adj_cm, MG, fuG),
                    panel(-psiC, "$-\\psi_C$ (móvil)\ntope " + potencia10(tp["psi_C"], 1), nlog(tp["psi_C"]),
                          matplotlib.colormaps["magma_r"], MQ, fuQ, piso=tp["psi_C"] * 1e-4 * 0.5)] + \
                   [panel(-psiIm[r], rf"$-\psi_{{\mathrm{{im}},{r + 1}}}$ ($\tau$ = {TAU_H[r]} h)" + "\ntope " + potencia10(tp[f"psi_Ci{r}"], 1),
                          nlog(tp[f"psi_Ci{r}"]), matplotlib.colormaps["magma_r"], MQ, fuQ, piso=tp[f"psi_Ci{r}"] * 1e-4 * 0.5)
                    for r in range(3)]
    d["barras"] = [(nPH, adj_cm, r"$\psi_h$ (escala de potencia 0.35)", np.array([0, 0.01, 0.1, 0.5, 1]) * tp["psi_H"],
                    FuncFormatter(lambda v, _: potencia10(v, 1))),
                   (LogNorm(1e-4, 1.0), matplotlib.colormaps["magma_r"], r"$-\psi_C,\ -\psi_{\mathrm{im},r}$ entre el tope de cada panel (log)",
                    [1e-4, 1e-3, 1e-2, 1e-1, 1], FixedFormatter(["10⁻⁴", "10⁻³", "10⁻²", "10⁻¹", "1"]))]
    return d


def main():
    cmap_main, cmap_h = get_colormaps()
    adj = modo == "adjuntos"
    a3 = etiqueta == "avance3"
    d = (datos_avance3 if a3 else datos_inicial)(adj, cmap_main, cmap_h)
    t_h, zp, paneles = d["t_h"], d["zp"], d["paneles"]

    def rejilla(p, k, a):
        g = p["M"] @ ((1 - a) * p["F"][k] + a * p["F"][k + 1])
        if p["piso"] is not None:
            g = np.maximum(g, p["piso"])
        return np.ma.masked_where(p["fuera"], g.reshape(NZ, NX))

    ts, kk, aa = tiempos(t_h, adj)
    os.makedirs(destino, exist_ok=True)
    for tema, col in TEMAS.items():
        fondo, texto = col["fondo"], col["texto"]
        plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": texto, "axes.labelcolor": texto,
                             "xtick.color": texto, "ytick.color": texto, "mathtext.fontset": "dejavusans"})
        # ── Dimensiones (pulgadas): dos columnas con el aspecto del dominio; bandas de barras de color ──
        W_IN, DPI = 13.44, 150
        ML, MR, HG = 0.35, 0.35, 0.7
        cw = (W_IN - ML - MR - HG) / 2
        ph = cw / DA
        BANDA = 0.78                                     # rótulo + marcas + barra + separación
        VG = 0.14
        if adj:
            alto = 0.06 + 3 * ph + 2 * VG + 0.06
        else:
            alto = 0.06 + BANDA + ph + 0.10 + BANDA + 2 * ph + VG + 0.06
        alto = np.ceil(alto * DPI / 2) * 2 / DPI         # píxeles pares (yuv420p)
        fig = plt.figure(figsize=(W_IN, alto), dpi=DPI)
        fig.patch.set_facecolor(fondo)
        fx = lambda x: x / W_IN
        fy = lambda y: 1 - y / alto                     # y medido desde arriba, en pulgadas

        def ejes(xi, ytop):
            ax = fig.add_axes([fx(xi), fy(ytop + ph), fx(cw), ph / alto])
            ax.set_xlim(XMIN, XMAX); ax.set_ylim(ZMIN, ZMAX)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_facecolor(fondo)
            for s_ in ax.spines.values():
                s_.set_visible(False)
            return ax

        def barra(x0, ancho, ytop, norma, cmap, rotulo, marcas=None, fmt=None):
            cax = fig.add_axes([fx(x0), fy(ytop + 0.62), fx(ancho), 0.13 / alto])
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norma)
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.ax.xaxis.set_ticks_position("top"); cb.ax.xaxis.set_label_position("top")
            cb.set_label(rotulo, fontsize=15, labelpad=6, color=texto)
            cb.ax.tick_params(labelsize=13, top=True, bottom=False, labelcolor=texto, color=texto)
            cb.ax.minorticks_off()
            cb.outline.set_edgecolor(texto); cb.outline.set_linewidth(0.6)
            if marcas is not None:
                cb.set_ticks(marcas)
            if fmt is not None:
                cb.ax.xaxis.set_major_formatter(fmt)

        xs = [ML, ML + cw + HG]
        B = d["barras"]
        if not adj:
            y1 = 0.06 + BANDA
            y2 = y1 + ph + 0.10 + BANDA
            pos = [(xs[0], y1), (xs[1], y1), (xs[0], y2), (xs[1], y2), (xs[0], y2 + ph + VG), (xs[1], y2 + ph + VG)]
            barra(xs[0], cw, 0.06, *B[0])
            barra(xs[1], cw, 0.06, *B[1])
            barra(xs[0], 2 * cw + HG, y1 + ph + 0.10, *B[2])
        else:
            ys = [0.06 + k * (ph + VG) for k in range(3)]
            pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[0], ys[1]), (xs[1], ys[1]), (xs[0], ys[2])]
            if len(B) == 1:
                barra(xs[1] + 0.25, cw - 0.5, ys[2] + 0.30, *B[0])
                fig.text(fx(xs[1] + 0.25), fy(ys[2] + 1.25), "Resueltos hacia atrás, de $T$ a 0.\nTodos en el mismo instante.",
                         fontsize=14, color=texto, va="top", linespacing=1.5)
            else:
                barra(xs[1] + 0.25, cw - 0.5, ys[2] - 0.05, *B[0])
                barra(xs[1] + 0.25, cw - 0.5, ys[2] + 0.80, *B[1])
                fig.text(fx(xs[1] + 0.25), fy(ys[2] + 1.62), "Resueltos hacia atrás, de $T$ a 0; todos en el mismo instante.",
                         fontsize=12.5, color=texto, va="top")

        imgs, quiv = [], None
        for i, p in enumerate(paneles):
            ax = ejes(*pos[i])
            clip = MplPolygon(DOMINIO, transform=ax.transData, fc="none", ec="none")
            ax.add_patch(clip)
            cm = copy.copy(p["cmap"]); cm.set_bad(fondo)
            if a3:                                       # como animate_grid_3col.py: lo que sale de la escala satura
                cm.set_under(cm(0.0)); cm.set_over(cm(1.0))
            im = ax.imshow(rejilla(p, kk[0], aa[0]), origin="lower", extent=[XMIN, XMAX, ZMIN, ZMAX], norm=p["norma"], cmap=cm,
                           aspect="auto", interpolation="antialiased")
            im.set_clip_path(clip)
            ax.add_patch(MplPolygon(DOMINIO, fc="none", ec="#999999", lw=0.6))
            # pozo (entubado desde la superficie y el punto de captación) y fuente
            ax.plot([X_POZO, X_POZO], [ZMAX, zp], color="white", lw=2.6, solid_capstyle="butt", zorder=6)
            ax.plot([X_POZO, X_POZO], [ZMAX, zp], color="black", lw=0.8, zorder=6)
            ax.plot([X_POZO], [zp], "o", ms=6, mfc="white", mec="black", mew=1.0, zorder=7)
            ax.plot([FUENTE[0]], [FUENTE[1]], "o", ms=7, mfc="none", mec="black", mew=1.2, zorder=7)
            ax.text(XMAX - 120, ZMIN + 220, p["rot"], ha="right", va="bottom", fontsize=16, color=texto, linespacing=1.3)
            if d["flechas"] is not None and i == 1:
                qx, qz, flechas, est = d["flechas"]
                quiv = ax.quiver(qx, qz, *flechas(kk[0], aa[0]), scale_units="width", headwidth=4, headlength=4, color="black",
                                 zorder=5, **est)
                quiv.set_clip_path(clip)
            imgs.append((im, p))

        if os.environ.get("REJILLA_PNG"):                # vista previa sin video: primer cuadro, o el instante REJILLA_PNG [h] si es > 1
            t_png = float(os.environ["REJILLA_PNG"])
            if t_png > 1:
                k = int(np.clip(np.searchsorted(t_h, t_png) - 1, 0, len(t_h) - 2))
                a = float(np.clip((t_png - t_h[k]) / (t_h[k + 1] - t_h[k]), 0, 1))
                for im, p in imgs:
                    im.set_data(rejilla(p, k, a))
                if quiv is not None:
                    quiv.set_UVC(*d["flechas"][2](k, a))
            fig.savefig(os.path.join(destino, f"{modo}_{tema}.png"), dpi=DPI, facecolor=fondo)
            plt.close(fig)
            continue
        sal = os.path.join(destino, f"{modo}_{tema}.mp4")
        escritor = FFMpegWriter(fps=FPS, codec="h264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart"])
        with escritor.saving(fig, sal, dpi=DPI):
            for k, a in zip(kk, aa):
                for im, p in imgs:
                    im.set_data(rejilla(p, k, a))
                if quiv is not None:
                    quiv.set_UVC(*d["flechas"][2](k, a))
                escritor.grab_frame()
        plt.close(fig)
        print(f"[rejilla] {sal}: {len(ts)} cuadros, t = {ts[0]:.0f} → {ts[-1]:.0f} h", flush=True)


if __name__ == "__main__":
    main()
