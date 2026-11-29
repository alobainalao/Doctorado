#!/usr/bin/env python
"""
animar_rejilla_simplificada.py  <campos|adjuntos>  [etiqueta]  [destino]

Rejilla 3 × 2 en video para la versión simplificada del avance 3 (láminas de campos y de adjuntos), con el procedimiento de
las rejillas de antes (scripts/animate_grid.py en e800350): cada panel es la interpolación lineal del campo P1 a una rejilla
regular, pintada con imshow y recortada al pentágono del dominio; ejes sin marcas; la figura tiene la relación de aspecto del
dominio; las paletas son las de view/plot.py:get_colormaps; las flechas de u, las de experimentos/animar.py. Un solo video
para todos los paneles, así que van sincronizados.

  campos:   h | |u| con flechas ; C_m | C_im,1 ; C_im,2 | C_im,3    (barras: h, |u| y una común a las cuatro C)
  adjuntos: ψ_h | −ψ_C ; −ψ_im,1 | −ψ_im,2 ; −ψ_im,3 | barra         (cada campo entre su máximo |ψ|, escala log simétrica)

Datos: data/output/simplificada_h2/<etiqueta>.npz de scripts/exportar_simplificada.py campos <etiqueta> … --adjunto (un
cuadro cada 2 pasos). Entre cuadros guardados se interpola linealmente en el tiempo: el video avanza a 40 h de simulación por
segundo (30 días en 18 s); los adjuntos corren de T hacia 0, como se resuelven. Dos versiones por lámina, con el fondo y el
color del texto de cada tema de la presentación (claro: negro sobre #FAFBFC; oscuro: rojo sobre #0B1724).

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
from matplotlib.colors import LogNorm, Normalize, SymLogNorm
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.path import Path as MplPath

from view.plot import get_colormaps

modo = sys.argv[1] if len(sys.argv) > 1 else "campos"
etiqueta = sys.argv[2] if len(sys.argv) > 2 else "inicial"
DIR_SIM = os.path.join(_CODIGO, "data", "output", "simplificada_h2")
destino = sys.argv[3] if len(sys.argv) > 3 else os.path.join(DIR_SIM, "videos")
CONFIG = os.path.join(_CODIGO, "config", "nitrato_vscale_malla_eje_g1_prom_h2.json")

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


def main():
    z = np.load(os.path.join(DIR_SIM, f"{etiqueta}.npz"), allow_pickle=True)
    tri = mtri.Triangulation(z["xy"][:, 0], z["xy"][:, 1], z["tri"])
    Mg, fuera, _ = matriz_interp(tri, XI.ravel(), ZI.ravel())
    fuera = fuera.reshape(NZ, NX)
    t_h, zp = np.asarray(z["t_h"], float), float(z["x"][-1])
    mgL = float(z["f"]) * 1000.0
    cmap_main, cmap_h = get_colormaps()
    adj = modo == "adjuntos"

    # campos de cada panel (n_cuadros × n_nodos), rótulo dentro del panel, norma y paleta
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
        paneles = [(z["H"], r"$h$", nH, cmap_main), (U, r"$|\mathbf{u}|$", nU, cmap_main),
                   (C[0], r"$C_m$ (móvil)", nC, cmap_h)] + \
                  [(C[r + 1], rf"$C_{{\mathrm{{im}},{r + 1}}}$ ($\tau$ = {TAU_H[r]} h)", nC, cmap_h) for r in range(3)]
    else:
        nA = SymLogNorm(linthresh=0.01, vmin=-1.0, vmax=1.0, base=10)
        def norm1(f):
            return f / max(float(np.max(np.abs(f))), 1e-300)
        paneles = [(norm1(z["psiH"]), r"$\psi_h$", nA, cmap_main), (norm1(-z["psiC"]), r"$-\psi_C$ (móvil)", nA, cmap_main)] + \
                  [(norm1(-z["psiIm"][r]), rf"$-\psi_{{\mathrm{{im}},{r + 1}}}$ ($\tau$ = {TAU_H[r]} h)", nA, cmap_main) for r in range(3)]

    # flechas de u (solo campos): dirección de u = −K_z(α²∂x h, ∂z h) con el gradiente P1 del triángulo de cada punto
    if not adj:
        qx, qz = np.meshgrid(np.linspace(XMIN, XMAX, QX), np.linspace(ZMIN, ZMAX, QZ))
        qx, qz = qx.ravel(), qz.ravel()
        dentro = MplPath(DOMINIO).contains_points(np.column_stack([qx, qz]))
        _, _, itq = matriz_interp(tri, qx, qz)
        dentro &= itq >= 0
        qx, qz, Tq = qx[dentro], qz[dentro], z["tri"][itq[dentro]]
        xy, a2 = z["xy"], float(json.load(open(CONFIG)).get("alpha", 2.0)) ** 2
        e1, e2 = xy[Tq[:, 1]] - xy[Tq[:, 0]], xy[Tq[:, 2]] - xy[Tq[:, 0]]
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]

        def flechas(h):
            d1, d2 = h[Tq[:, 1]] - h[Tq[:, 0]], h[Tq[:, 2]] - h[Tq[:, 0]]
            ux = -a2 * (d1 * e2[:, 1] - d2 * e1[:, 1]) / det
            uz = -(d2 * e1[:, 0] - d1 * e2[:, 0]) / det
            m = np.maximum(np.hypot(ux, uz), 1e-30)
            return ux / m, uz / m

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
            cb.outline.set_edgecolor(texto); cb.outline.set_linewidth(0.6)
            if marcas is not None:
                cb.set_ticks(marcas)
            if fmt is not None:
                cb.ax.xaxis.set_major_formatter(fmt)

        xs = [ML, ML + cw + HG]
        if not adj:
            y1 = 0.06 + BANDA
            y2 = y1 + ph + 0.10 + BANDA
            pos = [(xs[0], y1), (xs[1], y1), (xs[0], y2), (xs[1], y2), (xs[0], y2 + ph + VG), (xs[1], y2 + ph + VG)]
            from matplotlib.ticker import FormatStrFormatter
            barra(xs[0], cw, 0.06, nH, cmap_main, "Carga hidráulica $h$ [m]",
                  marcas=np.arange(nH.vmin, nH.vmax + 0.5, 1.0), fmt=FormatStrFormatter("%.0f"))
            barra(xs[1], cw, 0.06, nU, cmap_main, r"Velocidad de Darcy $|\mathbf{u}|$ [m/día] y dirección de $\mathbf{u}$")
            barra(xs[0], 2 * cw + HG, y1 + ph + 0.10, nC, cmap_h,
                  "Concentración de nitrato [mg/L]: móvil e inmóviles en la misma escala")
        else:
            ys = [0.06 + k * (ph + VG) for k in range(3)]
            pos = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[0], ys[1]), (xs[1], ys[1]), (xs[0], ys[2])]
            from matplotlib.ticker import FixedFormatter
            mk = [-1, -0.1, -0.01, 0, 0.01, 0.1, 1]
            barra(xs[1] + 0.25, cw - 0.5, ys[2] + 0.30, nA, cmap_main, r"$\psi\,/\,\max|\psi|$ de cada campo (escala logarítmica simétrica)",
                  marcas=mk, fmt=FixedFormatter(["−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1"]))
            fig.text(fx(xs[1] + 0.25), fy(ys[2] + 1.25), "Resueltos hacia atrás, de $T$ a 0.\nTodos en el mismo instante.",
                     fontsize=14, color=texto, va="top", linespacing=1.5)

        imgs, quiv = [], None
        for i, (F, rot, norma, cmap) in enumerate(paneles):
            ax = ejes(*pos[i])
            clip = MplPolygon(DOMINIO, transform=ax.transData, fc="none", ec="none")
            ax.add_patch(clip)
            cm = copy.copy(cmap); cm.set_bad(fondo)
            im = ax.imshow(np.ma.masked_where(fuera, (Mg @ F[kk[0]]).reshape(NZ, NX)), origin="lower",
                           extent=[XMIN, XMAX, ZMIN, ZMAX], norm=norma, cmap=cm, aspect="auto", interpolation="antialiased")
            im.set_clip_path(clip)
            ax.add_patch(MplPolygon(DOMINIO, fc="none", ec="#999999", lw=0.6))
            # pozo (entubado desde la superficie y el punto de captación) y fuente
            ax.plot([X_POZO, X_POZO], [ZMAX, zp], color="white", lw=2.6, solid_capstyle="butt", zorder=6)
            ax.plot([X_POZO, X_POZO], [ZMAX, zp], color="black", lw=0.8, zorder=6)
            ax.plot([X_POZO], [zp], "o", ms=6, mfc="white", mec="black", mew=1.0, zorder=7)
            ax.plot([FUENTE[0]], [FUENTE[1]], "o", ms=7, mfc="none", mec="black", mew=1.2, zorder=7)
            ax.text(XMAX - 120, ZMIN + 220, rot, ha="right", va="bottom", fontsize=16, color=texto)
            if not adj and i == 1:
                quiv = ax.quiver(qx, qz, *flechas(z["H"][kk[0]]), scale=50, scale_units="width", width=0.0015,
                                 headwidth=4, headlength=4, color="black", alpha=0.7, zorder=5)
                quiv.set_clip_path(clip)
            imgs.append((im, F))

        if os.environ.get("REJILLA_PNG"):                # vista previa del primer cuadro, sin video
            fig.savefig(os.path.join(destino, f"{modo}_{tema}.png"), dpi=DPI, facecolor=fondo)
            plt.close(fig)
            continue
        sal = os.path.join(destino, f"{modo}_{tema}.mp4")
        escritor = FFMpegWriter(fps=FPS, codec="h264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart"])
        with escritor.saving(fig, sal, dpi=DPI):
            for k, a in zip(kk, aa):
                for im, F in imgs:
                    f = (1 - a) * F[k] + a * F[k + 1]
                    im.set_data(np.ma.masked_where(fuera, (Mg @ f).reshape(NZ, NX)))
                if quiv is not None:
                    quiv.set_UVC(*flechas((1 - a) * z["H"][k] + a * z["H"][k + 1]))
                escritor.grab_frame()
        plt.close(fig)
        print(f"[rejilla] {sal}: {len(ts)} cuadros, t = {ts[0]:.0f} → {ts[-1]:.0f} h", flush=True)


if __name__ == "__main__":
    main()
