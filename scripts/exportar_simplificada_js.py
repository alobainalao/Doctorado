"""
Módulos JS de la versión simplificada del avance 3 (src/slides-avance3s/), solo MRMT por bloques con elementos finitos:

  optimoBloque.js  trayectoria de la optimización de mrmt_block (serie 33: optimizacion_<V>/mrmt_block_progreso.jsonl y
                   su continuación mrmt_block_sigue, con el número de iteración acumulado), controles inicial y último,
                   pruebas de consistencia (zp200, reinicio25) y la verificación del gradiente en la configuración real
                   (data/output/simplificada/verif_*.json).
  camposBloque.js  bandas de nivel de h, |u|, C y C_im,r (y de ψ_h, ψ_C, ψ_im,r) del control inicial y del último
                   iterado, en las coordenadas de slides-avance3/escena.jsx (x' = (x − 816)/9.939, z' = (250.5 − z)/9.939),
                   y las series en el pozo; de data/output/simplificada/{inicial,optimo}.npz (scripts/exportar_simplificada.py).
  animBloque.js    ráster de h, |u| y C_m (y de ψ_h, ψ_C, ψ_im,r) en TODOS los cuadros guardados (uno cada 2 pasos), en una
                   rejilla NX × NY de la escena, cuantizado a 8 bits en la escala de cada campo (lineal para h, logarítmica para
                   |u| y C, logarítmica simétrica para los adjuntos) y comprimido por tramos (RLE) en base64, para la animación
                   continua y sincronizada de las láminas de campos y de adjuntos (28-nov-2026). 0 = fuera del dominio.

    python3 scripts/exportar_simplificada.py js [ruta_de_la_presentacion]
"""
import glob
import json
import os

import numpy as np

CODIGO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Serie 33 por defecto; la 34 (experimentos/serie34_diseno.md) con SIMPL_SERIE=34, SIMPL_VARIANTE=…_prom_h2 y SIMPL_SUFIJO=_h2:
# principal R1 (mrmt_block_r1), consistencia R2 (reanudación exacta desde la iteración 25 de R1) y R3 (z_p⁰ = −200 m).
SERIE = os.environ.get("SIMPL_SERIE", "33")
V = os.environ.get("SIMPL_VARIANTE", "nitrato_vscale_malla_eje_g1_prom")
DIR_OPT = os.path.join(CODIGO, "data", "output", f"optimizacion_{V}")
DIR_SIM = os.path.join(CODIGO, "data", "output", "simplificada" + os.environ.get("SIMPL_SUFIJO", ""))
PRES_DEF = os.path.join(os.path.dirname(CODIGO), "presentaciones", "avance1-doc-simplificada")
ESC = 9.939                         # m por unidad de escena


def jsonl(ruta):
    return [json.loads(l) for l in open(ruta)] if os.path.exists(ruta) else []


def con_continuacion(nombre):
    """Serie 34: iterados de una corrida y de su continuación <nombre>_sigue (reanudación exacta desde su último estado con
    tope de iteraciones mayor, hasta χ < 10⁻⁴; su 1.ª línea repite el último iterado), numerados como la corrida."""
    tray = jsonl(os.path.join(DIR_OPT, f"mrmt_block_{nombre}_progreso.jsonl"))
    sig = jsonl(os.path.join(DIR_OPT, f"mrmt_block_{nombre}_sigue_progreso.jsonl"))
    if tray and sig:
        base = tray[-1]["nit"] - 1
        tray += [r for r in (dict(r, nit=r["nit"] + base) for r in sig) if r["nit"] > tray[-1]["nit"]]
    return tray


def trayectoria():
    """Iterados de la corrida principal y de su continuación (la 1.ª línea de «sigue» repite el último iterado)."""
    if SERIE == "34":
        return con_continuacion("r1")
    tray = jsonl(os.path.join(DIR_OPT, "mrmt_block_progreso.jsonl"))
    # continuaciones en orden (sigue2 reanuda la que mató el OOM el 26-nov); cada una repite el último iterado de la anterior
    for etq in ("sigue", "sigue2", "sigue3"):
        base = tray[-1]["nit"] - 1
        sig = [dict(r, nit=r["nit"] + base) for r in jsonl(os.path.join(DIR_OPT, f"mrmt_block_{etq}_progreso.jsonl"))]
        tray += [r for r in sig if r["nit"] > tray[-1]["nit"]]
    return tray


def optimo_js():
    tray = trayectoria()
    ult, ini = tray[-1], tray[0]
    cons = {}
    if SERIE == "34":
        # R2 empieza en un iterado de R1: su nit 1 es la iteración de R1 cuyo punto coincide con su primer punto
        for etq, nombre in (("reanudacion", "r2"), ("zp200", "r3")):
            t = con_continuacion(nombre)
            if not t:
                continue
            previas = 0
            if nombre == "r2":
                previas = next((r["nit"] - 1 for r in tray if np.array_equal(r["x"], t[0]["x"])), 24)
            cons[etq] = dict(nit=t[-1]["nit"] + previas, J=t[-1]["J"], chi=t[-1]["chi"], zp=t[-1]["x"][-1], previas=previas,
                             historia=[[r["nit"] + previas, r["J"], r["chi"], r["x"][-1]] for r in t])
            if nombre == "r2":              # diferencia con R1 en cada iteración común: la prueba de consistencia
                ref = {r["nit"]: np.asarray(r["x"]) for r in tray}
                cons[etq]["dif"] = [[r["nit"] + previas, float(np.max(np.abs(np.asarray(r["x"]) - ref[r["nit"] + previas])))]
                                    for r in t if r["nit"] + previas in ref]
    for etq, previas in (() if SERIE == "34" else (("zp200", 0), ("reinicio25", 25))):
        t = jsonl(os.path.join(DIR_OPT, f"mrmt_block_{etq}_progreso.jsonl"))
        if t:
            base = t[-1]["nit"] - 1
            t += [dict(r, nit=r["nit"] + base) for r in jsonl(os.path.join(DIR_OPT, f"mrmt_block_{etq}_sigue_progreso.jsonl"))[1:]]
        if t:
            cons[etq] = dict(nit=t[-1]["nit"] + previas, J=t[-1]["J"], chi=t[-1]["chi"], zp=t[-1]["x"][-1],
                             historia=[[r["nit"] + previas, r["J"], r["chi"], r["x"][-1]] for r in t])
    z0 = json.load(open(os.path.join(CODIGO, "config", f"{V}.json")))["z0"]

    def grad_eco(z):
        # gradiente de J2 + J3, con J2 = c2 (z_p − z0)² y J3 = c3 Σ Q² |z_p − z0| (pesos de los valores en ese punto); ∇J1 = ∇Ĵ − esto
        Q, zp = z["x"][:-1], z["x"][-1]
        c2, c3 = float(z["J2"]) / (zp - z0) ** 2, float(z["J3"]) / (np.sum(Q ** 2) * abs(zp - z0))
        return np.concatenate([2 * c3 * Q * abs(zp - z0), [2 * c2 * (zp - z0) + c3 * np.sum(Q ** 2) * np.sign(zp - z0)]])

    ref = os.path.join(DIR_SIM, "inicial.npz")
    z = np.load(ref) if os.path.exists(ref) else None
    g = z["grad"] if z is not None and "grad" in z.files else None
    verif = []
    if g is not None:
        g_eco = grad_eco(z)
        for ruta in sorted(glob.glob(os.path.join(DIR_SIM, "verif_inicial_*.json"))):
            v = json.load(open(ruta))
            sd = np.asarray(v["s"]) * np.asarray(v["d"])
            fd = (v["mas"]["J"] - v["menos"]["J"]) / (2 * v["delta"])
            fd1 = (v["mas"]["J1"] - v["menos"]["J1"]) / (2 * v["delta"])
            ad, ad1 = float(g @ sd), float((g - g_eco) @ sd)
            # Ĵ(x⁰ ± δ s⊙d) y Ĵ(x⁰) para la prueba de Taylor de un lado (restos r₀ = |Ĵ₊ − Ĵ₀|, r₁ = |Ĵ₊ − Ĵ₀ − δ A|)
            verif.append(dict(direccion=v["direccion"], delta=v["delta"], adjunto=ad, fd=fd, err=abs(ad - fd) / abs(fd),
                              adjunto_J1=ad1, fd_J1=fd1, err_J1=abs(ad1 - fd1) / abs(fd1),
                              Jmas=float(v["mas"]["J"]), Jmenos=float(v["menos"]["J"]), J0=float(z["J"])))
        g = g.tolist()
    # 1-dic: la misma verificación en el óptimo de R1 con 10 direcciones al azar (semillas 42…51), ∇Ĵ(û) de optimo_adj.npz
    # (data/output/_logs_malla_conos/cola_verif_optimo.py); dz = metros que se mueve z_p por unidad de δ en esa dirección
    verif_opt, ref = [], os.path.join(DIR_SIM, "optimo_adj.npz")
    if os.path.exists(ref):
        zo = np.load(ref)
        go, go_eco = zo["grad"], grad_eco(zo)
        for ruta in sorted(glob.glob(os.path.join(DIR_SIM, "verif_optimo_azar_s*_*.json"))):
            v = json.load(open(ruta))
            sd = np.asarray(v["s"]) * np.asarray(v["d"])
            verif_opt.append(dict(semilla=v["semilla"], delta=v["delta"], dz=float(sd[-1]), adjunto=float(go @ sd),
                                  fd=(v["mas"]["J"] - v["menos"]["J"]) / (2 * v["delta"]), adjunto_J1=float((go - go_eco) @ sd),
                                  fd_J1=(v["mas"]["J1"] - v["menos"]["J1"]) / (2 * v["delta"])))
    terminos = {}
    for etq in ("inicial", "optimo"):
        r = os.path.join(DIR_SIM, f"{etq}.npz")
        if os.path.exists(r):
            z = np.load(r)
            terminos[etq] = dict(J=float(z["J"]), J1=float(z["J1"]), J2=float(z["J2"]), J3=float(z["J3"]),
                                 x=z["x"].tolist(), origen=json.loads(str(z["origen"])))
    return dict(nit=ult["nit"], J=ult["J"], chi=ult["chi"], zp=ult["x"][-1], Q=ult["x"][:-1],
                Q0=ini["x"][:-1], zp0=ini["x"][-1], J0=ini["J"],
                historia=[[r["nit"], r["J"], r["chi"], r["x"][-1]] for r in tray],
                consistencia=cons, verificacion=verif, grad0=g, terminos=terminos, verificacion_optimo=verif_opt)


def ruta_svg(path):
    """Path de matplotlib (vértices en m) → «M…L…Z» en coordenadas de escena, con un decimal."""
    v = path.vertices
    cod = path.codes if path.codes is not None else np.full(len(v), 2)
    trozos, prev = [], None
    for (px, pz), c in zip(v, cod):
        if c == 79:
            trozos.append("Z"); prev = None
            continue
        q = (round((px - 816.0) / ESC, 1), round((250.5 - pz) / ESC, 1))
        if c == 1:
            trozos.append(f"M{q[0]:g} {q[1]:g}"); prev = q
        elif q != prev:
            trozos.append(f"L{q[0]:g} {q[1]:g}"); prev = q
    return "".join(trozos)


def bandas(tri, valores, niveles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    cs = ax.tricontourf(tri, valores, levels=niveles, extend="neither")
    if hasattr(cs, "get_paths"):                             # matplotlib ≥ 3.8: un Path compuesto por nivel
        out = [ruta_svg(p) for p in cs.get_paths()]
    else:
        out = ["".join(ruta_svg(p) for p in c.get_paths()) for c in cs.collections]
    plt.close(fig)
    return out


T_ESTADO = (120.0, 240.0, 480.0, 720.0)   # t [h] de los cuadros del estado: 5, 10, 20 y 30 días
NX, NY = 320, 96                           # ráster de la animación (escena 1000 × 296: celdas de 31 × 31 m)
CADA_ADJ = 2                               # los adjuntos, uno de cada 2 cuadros guardados
PISO_C, PISO_U, PISO_ADJ = 0.1, 1e-3, 0.01   # mínimos de las escalas logarítmicas: mg/L, m/día y fracción del máximo |ψ|
QX, QZ = 40, 13                            # flechas de u: la rejilla de los videos (experimentos/animar.py, Q_PTS)


def alfa_config():
    """Anisotropía α (K_x = α² K_z) de la configuración de la serie (SIMPL_VARIANTE); 2.0 por omisión, como parameters.py."""
    import json
    r = os.path.join(CODIGO, "config", os.environ.get("SIMPL_VARIANTE", "nitrato_vscale_malla_eje_g1_prom_h2") + ".json")
    try:
        return float(json.load(open(r)).get("alpha", 2.0))
    except (OSError, ValueError):
        return 2.0


def flechas_js(z, finder):
    """Dirección de la velocidad de Darcy en cada cuadro, como en los videos de la investigación (experimentos/animar.py,
    fenicsx/io.py:_render_velocity): flechas de largo fijo (solo dirección) en una rejilla regular de QX × QZ puntos sobre la caja
    del dominio, los que caen dentro. u = −K_z(α²∂x h, ∂z h): con el gradiente de h P1 del triángulo que contiene cada punto
    (K_z es un escalar en cada punto y no cambia la dirección). Ángulo en la escena (x a la derecha, z' hacia abajo; la escena
    tiene la misma escala en x y en z), cuantizado a 256 pasos por vuelta, un vector uint8 en base64 por cuadro."""
    import base64
    qx, qz = np.meshgrid(np.linspace(816.0, 10755.0, QX), np.linspace(-2690.5, 250.5, QZ))
    px, pz = qx.ravel(), qz.ravel()
    it = finder(px, pz)
    dentro = it >= 0
    px, pz, T = px[dentro], pz[dentro], z["tri"][it[dentro]]
    xy, a2 = z["xy"], alfa_config() ** 2
    e1, e2 = xy[T[:, 1]] - xy[T[:, 0]], xy[T[:, 2]] - xy[T[:, 0]]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    cuadros = []
    for h in z["H"]:
        d1, d2 = h[T[:, 1]] - h[T[:, 0]], h[T[:, 2]] - h[T[:, 0]]
        gx = (d1 * e2[:, 1] - d2 * e1[:, 1]) / det
        gz = (d2 * e1[:, 0] - d1 * e2[:, 0]) / det
        ang = np.arctan2(gz, -a2 * gx)                 # escena: (u_x, −u_z) = (−α²∂x h, +∂z h)
        cuadros.append(base64.b64encode(np.mod(np.round(ang / (2 * np.pi) * 256), 256).astype(np.uint8).tobytes()).decode())
    return dict(x=[round(float(v - 816.0) / ESC, 1) for v in px], z=[round(float(250.5 - v) / ESC, 1) for v in pz], cuadros=cuadros)


def rle_b64(a):
    """Compresión por tramos de un vector uint8: pares (valor, largo ≤ 255) en base64."""
    import base64
    a = np.asarray(a, np.uint8).ravel()
    corte = np.flatnonzero(np.diff(a)) + 1
    ini = np.r_[0, corte]
    largo = np.diff(np.r_[ini, len(a)])
    val, lar = [], []
    for v, n in zip(a[ini], largo):
        while n > 255:
            val.append(v); lar.append(255); n -= 255
        val.append(v); lar.append(n)
    return base64.b64encode(np.stack([val, lar], axis=1).astype(np.uint8).tobytes()).decode()


def cuantizar(v, escala):
    """Campo → uint8 en 1…255 según la escala (0 queda para fuera del dominio); NaN → 0."""
    if escala["tipo"] == "lin":
        s = (v - escala["min"]) / (escala["max"] - escala["min"])
    elif escala["tipo"] == "log":
        s = (np.log10(np.clip(v, escala["min"], None)) - np.log10(escala["min"])) / (np.log10(escala["max"]) - np.log10(escala["min"]))
    else:                                   # symlog: signo · log10(|v|/máx) entre el piso y 1, centro en 128
        r = np.abs(v) / escala["max"]
        s = 0.5 + 0.5 * np.sign(v) * np.clip((np.log10(np.clip(r, 1e-300, None)) - np.log10(escala["piso"])) / -np.log10(escala["piso"]), 0, 1)
    q = np.clip(np.round(1 + 254 * np.clip(s, 0, 1)), 1, 255)
    return np.where(np.isnan(v), 0, q).astype(np.uint8)


def raster_js(z, tri):
    """Ráster de todos los cuadros de un .npz para la animación: {t_h, nx, ny, campo: {escala, cuadros: [rle_b64…]}}."""
    import matplotlib.tri as mtri
    xs = 816.0 + ESC * (np.arange(NX) + 0.5) * 1000.0 / NX
    zs = 250.5 - ESC * (np.arange(NY) + 0.5) * 296.0 / NY
    XX, ZZ = np.meshgrid(xs, zs)                       # fila j = z', columna i = x'
    finder = tri.get_trifinder()

    def malla(campo):
        return mtri.LinearTriInterpolator(tri, campo, trifinder=finder)(XX, ZZ).filled(np.nan)

    mgL = float(z["f"]) * 1000.0
    sal = dict(t_h=[float(t) for t in z["t_h"]], nx=NX, ny=NY)
    H, U, C = z["H"], z["U"] * 86400.0, z["C"] * mgL
    esc = {"H": dict(tipo="lin", min=float(np.floor(H.min())), max=float(np.ceil(H.max())), unidad="m"),
           "U": dict(tipo="log", min=PISO_U, max=float(U.max()), unidad="m/día"),
           "C": dict(tipo="log", min=PISO_C, max=float(C.max()), unidad="mg/L")}
    for k, campo in (("H", H), ("U", U), ("C", C)):
        sal[k] = dict(escala=esc[k], cuadros=[rle_b64(cuantizar(malla(c), esc[k])) for c in campo])
    sal["flechas"] = flechas_js(z, finder)
    if "psiH" in z.files:
        ka = list(range(0, len(z["t_h"]), CADA_ADJ))
        if ka[-1] != len(z["t_h"]) - 1:
            ka.append(len(z["t_h"]) - 1)
        sal["t_adj_h"] = [float(z["t_h"][k]) for k in ka]

        def adj(campo):
            campo = campo[ka]
            e = dict(tipo="symlog", max=float(np.max(np.abs(campo))), piso=PISO_ADJ, unidad="ψ / máx |ψ|")
            return dict(escala=e, cuadros=[rle_b64(cuantizar(malla(c), e)) for c in campo])
        sal["psiH"], sal["psiC"] = adj(z["psiH"]), adj(-z["psiC"])
        sal["psiIm"] = [adj(-c) for c in z["psiIm"]]
    return sal
T_ADJ = (120.0, 360.0, 600.0)             # t [h] de los cuadros de los adjuntos: 5, 15 y 25 días


def anim_js():
    import matplotlib.tri as mtri
    sal = {}
    for etq in ("inicial", "optimo"):
        r = os.path.join(DIR_SIM, f"{etq}.npz")
        if os.path.exists(r):
            z = np.load(r)
            sal[etq] = raster_js(z, mtri.Triangulation(z["xy"][:, 0], z["xy"][:, 1], z["tri"]))
    return sal


def campos_js():
    import matplotlib.tri as mtri
    sal = {}
    # mismas bandas de C en las dos simulaciones (la lámina de resultados las compara): hasta el máximo de ambas
    cmax = max([float(np.load(os.path.join(DIR_SIM, f"{e}.npz"))["C"].max() * np.load(os.path.join(DIR_SIM, f"{e}.npz"))["f"] * 1000.0)
                for e in ("inicial", "optimo") if os.path.exists(os.path.join(DIR_SIM, f"{e}.npz"))] or [1.0])
    nc = [v for v in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if v < cmax] + [cmax * 1.0001]
    for etq in ("inicial", "optimo"):
        r = os.path.join(DIR_SIM, f"{etq}.npz")
        if not os.path.exists(r):
            continue
        z = np.load(r)
        tri = mtri.Triangulation(z["xy"][:, 0], z["xy"][:, 1], z["tri"])
        mgL = float(z["f"]) * 1000.0                         # C del modelo → mg/L de nitrato
        t_h = list(np.round(z["t_h"], 6))
        ke = [t_h.index(t) for t in T_ESTADO]
        H, U, C = z["H"][ke], z["U"][ke] * 86400.0, z["C"][ke] * mgL
        d = dict(t_h=list(T_ESTADO), x=z["x"].tolist(), Cpozo=(z["Cpozo"] * mgL).tolist(), Hpozo=z["Hpozo"].tolist(),
                 t_pasos_h=z["t_pasos_h"].tolist(), Cmax=float(C.max()), Cim_max=[float(c.max() * mgL) for c in z["Cim"][:, ke]],
                 J=float(z["J"]), J1=float(z["J1"]), J2=float(z["J2"]), J3=float(z["J3"]))
        nh = np.linspace(np.floor(H.min()), np.ceil(H.max()), 13)
        d["H"] = dict(niveles=nh.tolist(), unidad="m", bandas=[bandas(tri, h, nh) for h in H])
        nu = [v for v in np.logspace(-3, 3, 13) if v < U.max()] + [U.max() * 1.0001]
        d["U"] = dict(niveles=nu, unidad="m/día", log=True, bandas=[bandas(tri, np.clip(u, nu[0], None), nu) for u in U])
        d["C"] = dict(niveles=nc, unidad="mg/L", bandas=[bandas(tri, c, nc) for c in C])
        if "psiH" in z.files:
            # adjuntos: cada uno entre su máximo |ψ| en los cuadros elegidos (adimensional), bandas simétricas en escala logarítmica
            ka = [t_h.index(t) for t in T_ADJ]
            pos = [0.01, 0.03, 0.1, 0.3, 1.0001]
            niv = [-v for v in pos[::-1]] + pos

            def adj(campo):
                campo = campo[ka]
                m = float(np.max(np.abs(campo)))
                return dict(niveles=niv, bandas=[bandas(tri, c / m, niv) for c in campo])
            d["t_adj_h"] = list(T_ADJ)
            d["psiH"], d["psiC"] = adj(z["psiH"]), adj(-z["psiC"])
            d["psiIm"] = [adj(-c) for c in z["psiIm"]]
        sal[etq] = d
    return sal


# Serie 33 (carga en P1, data/output/optimizacion_nitrato_vscale_malla_eje_g1_prom): los tres modelos con su corrida principal, la
# reanudación desde la iteración 25 (reinicio25: SIN el estado del optimizador, se reinicia desde ese punto) y el arranque en
# z_p⁰ = −200 m (zp200), cada una unida a sus continuaciones (_sigue; en mrmt_block la principal sigue en _sigue2, el primer
# _sigue se abortó a los 8 iterados). Todas se pararon a mano o por la parada práctica de entonces, sin χ < 10⁻⁴ (pedido del
# usuario del 29-nov: incorporarlas como resultados preliminares). Por corrida: [iteración acumulada, Ĵ, χ, z_p].
SERIE33 = os.path.join(CODIGO, "data", "output", "optimizacion_nitrato_vscale_malla_eje_g1_prom")
CADENAS33 = {
    "adr": {"principal": ["adr", "adr_sigue"], "reinicio25": ["adr_reinicio25"], "zp200": ["adr_zp200", "adr_zp200_sigue"]},
    "mrmt_semi": {"principal": ["mrmt_semi", "mrmt_semi_sigue"], "reinicio25": ["mrmt_semi_reinicio25"], "zp200": ["mrmt_semi_zp200"]},
    "mrmt_block": {"principal": ["mrmt_block", "mrmt_block_sigue2"], "reinicio25": ["mrmt_block_reinicio25", "mrmt_block_reinicio25_sigue"],
                   "zp200": ["mrmt_block_zp200", "mrmt_block_zp200_sigue"]},
}


def serie33_js():
    sal = {}
    for m, corridas in CADENAS33.items():
        sal[m] = {}
        for c, archivos in corridas.items():
            hist, base = [], 24 if c == "reinicio25" else 0     # el iterado 1 de reinicio25 es el 25 de la principal
            for k, a in enumerate(archivos):
                L = jsonl(os.path.join(SERIE33, f"{a}_progreso.jsonl"))
                if k:
                    L = L[1:]                                      # el iterado 1 de una continuación repite el último
                for r in L:
                    base += 1
                    hist.append([base, round(float(r["J"]), 7), float(f"{float(r['chi']):.3g}"), round(float(r["x"][-1]), 2)])
            fin = json.load(open(os.path.join(SERIE33, f"{archivos[-1]}.json"))) if os.path.exists(os.path.join(SERIE33, f"{archivos[-1]}.json")) else {}
            sal[m][c] = dict(historia=hist, msg=fin.get("msg", ""))
    return sal


# Casos de validación del modelo por bloques con la configuración de la serie 34 (pedido del usuario del 30-nov-2026: «correr
# los casos benchmark con este modelo»): config/<V>_<caso>.json, salidas en optimizacion_<V>_<caso>/mrmt_block*. Lo que se
# espera sale sin EDP: sin nitrato, el problema cuadrático de experimentos/validacion_esperada.py (esperado.json); sin
# demanda, Q = 0 (bombear solo cuesta) con el tanque quieto en S_0; sin costos (koppa = 0, peso_op = 0), solo J_m: el pozo
# baja hasta donde la pluma no llega y Ĵ → 0.
CASOS_VAL = ("sin_demanda", "sin_nitrato", "sin_costos")


def validacion_js():
    from types import SimpleNamespace
    from funtions import water_supply as ws
    sal = {}
    for caso in CASOS_VAL:
        dir_c = os.path.join(CODIGO, "data", "output", f"optimizacion_{V}_{caso}")
        tray = jsonl(os.path.join(dir_c, "mrmt_block_progreso.jsonl"))
        # continuación exacta <caso>/mrmt_block_sigue (30-nov: detenidas en las it. 48 y 47 y reanudadas con --restaurar); su 1.ª
        # línea repite el último iterado; se numera como la corrida
        sig = jsonl(os.path.join(dir_c, "mrmt_block_sigue_progreso.jsonl"))
        if tray and sig:
            base = tray[-1]["nit"] - 1
            tray += [r for r in (dict(r, nit=r["nit"] + base) for r in sig) if r["nit"] > tray[-1]["nit"]]
        ruta_e = os.path.join(dir_c, "esperado.json")
        esp = json.load(open(ruta_e)) if os.path.exists(ruta_e) else None
        if not tray:
            sal[caso] = dict(estado="sin datos")
            if esp:
                sal[caso]["esperado"] = dict(zp=esp["zp"], J=esp["J"], J2=esp["J2"], J3=esp["J3"], Q=esp["Q"], S=esp["S"])
            continue
        p = SimpleNamespace(**json.load(open(os.path.join(CODIGO, "config", f"{V}_{caso}.json"))))
        x = np.asarray(tray[-1]["x"], float)
        ruta_fin = next((r for r in (os.path.join(dir_c, f"mrmt_block{e}.json") for e in ("_sigue", "")) if os.path.exists(r)), None)
        fin = json.load(open(ruta_fin)) if ruta_fin else None
        S = [p.S0] + ws.storage_trajectory(x[:-1], p).tolist()
        d = dict(estado="final" if fin else "en curso", msg=fin["msg"] if fin else "", nit=int(tray[-1]["nit"]),
                 J=float(tray[-1]["J"]), chi=float(tray[-1]["chi"]), zp=float(x[-1]),
                 Q=[round(float(q), 5) for q in x[:-1]], S=[round(float(s), 1) for s in S],
                 historia=[[int(r["nit"]), round(float(r["J"]), 8), float(f"{float(r['chi']):.3g}"), round(float(r["x"][-1]), 3)] for r in tray],
                 terminos=fin["tabla"]["optimo"] if fin else None, inicio=fin["tabla"]["x0"] if fin else None)
        if esp:
            e = esp
            d["esperado"] = dict(zp=e["zp"], J=e["J"], J2=e["J2"], J3=e["J3"], Q=e["Q"], S=e["S"])
            d["dif_Q"] = float(np.max(np.abs(np.asarray(e["Q"]) - x[:-1])))
        sal[caso] = d
    return sal


def estado_r1_js():
    """Estado de trust-constr guardado en cada iteración de R1 y su continuación (mrmt_block_r1[_sigue]_estado/itNNN.npz):
    [nit, μ, tolerancia del subproblema, radio, penalización, ¿se movió x?], con Ĵ, χ y z_p del registro de progreso."""
    filas = {}
    for d in ("mrmt_block_r1_estado", "mrmt_block_r1_sigue_estado"):
        for f in sorted(glob.glob(os.path.join(DIR_OPT, d, "it*.npz"))):
            z = np.load(f, allow_pickle=True)
            # la continuación repite el último estado de la corrida: se conserva el de la corrida
            filas.setdefault(int(z["nit"]), (float(z["barrera"]), float(z["tolerancia"]), float(z["radio"]), float(z["penalizacion"]), z["x"].copy()))
    prog = {int(r["nit"]): r for r in con_continuacion("r1")}
    sal, prev = [], None
    for n in sorted(filas):
        mu, tol, rad, pen, x = filas[n]
        r = prog.get(n, {})
        sal.append([n, float(f"{mu:.4g}"), float(f"{tol:.4g}"), float(f"{rad:.4g}"), pen, prev is None or bool(np.any(x != prev)),
                    round(float(r.get("J", float("nan"))), 8), float(f"{float(r.get('chi', float('nan'))):.3g}"), round(float(x[-1]), 3)])
        prev = x
    return sal


def uad_js():
    """Datos de U_ad para la lámina de estudio de las 360 desigualdades: Q̄_n (disponibilidad horaria de la bomba), demanda d_n,
    V_s·Δt, S_0, S_max, ventana W y cota del ciclo, y el óptimo de R1 (Q_n, S_n, sumas por ventana)."""
    from types import SimpleNamespace
    from funtions import water_supply as ws
    p = SimpleNamespace(**json.load(open(os.path.join(CODIGO, "config", f"{V}.json"))))
    nt = int(round(p.T / p.dt))
    Ad, ld, ud = ws.pump_duty_constraint(p, nt + 1, p.Q_max)
    x = np.asarray(con_continuacion("r1")[-1]["x"], float)
    Q = x[:-1]
    return dict(Qbar=[round(float(q), 5) for q in ws.pump_upper_bounds(p, nt, p.Q_max)],
                d=[round(float(v), 1) for v in ws.demand_vector(p, nt)], VsDt=float(p.Vscale * p.dt), S0=float(p.S0), Smax=float(p.S_max),
                Qmax=float(p.Q_max), zmin=float(p.zp_min), zmax=float(p.zp_max), W=int(np.count_nonzero(Ad[0])), cota_ciclo=float(ud[0]),
                ton=float(p.pump_ton), toff=float(p.pump_toff), dt_h=float(p.dt) / 3600.0,
                Q=[round(float(q), 5) for q in Q], S=[round(float(s), 2) for s in ws.storage_trajectory(Q, p)],
                ciclo=[round(float(v), 5) for v in Ad[:, :-1] @ Q], zp=float(x[-1]))


def validacion_main(pres=None):
    pres = pres or PRES_DEF
    dest = os.path.join(pres, "src", "slides-avance3s")
    v = validacion_js()
    with open(os.path.join(dest, "validacionBloque.js"), "w") as fh:
        fh.write(f"// Generado por codigo/scripts/exportar_simplificada_js.py (validación del modelo por bloques, configuración {V}). No editar a mano.\n")
        fh.write("export const VALIDACION = " + json.dumps(v, separators=(",", ":"), ensure_ascii=False) + ";\n")
        fh.write("export const UAD = " + json.dumps(uad_js(), separators=(",", ":")) + ";\n")
    print("validacionBloque.js: " + ", ".join(f"{k} {c.get('estado')} it {c.get('nit', '-')}" for k, c in v.items()))
    e = estado_r1_js()
    with open(os.path.join(dest, "estadoR1.js"), "w") as fh:
        fh.write("// Generado por codigo/scripts/exportar_simplificada_js.py: estado de trust-constr en cada iteración de R1 (serie 34)"
                 " [nit, μ, tolerancia, radio, penalización, x se movió, Ĵ, χ, z_p]. No editar a mano.\n")
        fh.write("export const ESTADO_R1 = " + json.dumps(e, separators=(",", ":")) + ";\n")
    print(f"estadoR1.js: {len(e)} iteraciones")


def main(pres=None):
    pres = pres or PRES_DEF
    dest = os.path.join(pres, "src", "slides-avance3s")
    o = optimo_js()
    with open(os.path.join(dest, "optimoBloque.js"), "w") as fh:
        fh.write(f"// Generado por codigo/scripts/exportar_simplificada_js.py (serie {SERIE}, MRMT por bloques, FEniCSx). No editar a mano.\n")
        fh.write("export const BLOQUE = " + json.dumps(o, separators=(",", ":")) + ";\n")
    print(f"optimoBloque.js: iterado {o['nit']}, Ĵ={o['J']:.6f}, z_p={o['zp']:.2f}, verificaciones {len(o['verificacion'])}, en el óptimo {len(o['verificacion_optimo'])}")
    s33 = serie33_js()
    with open(os.path.join(dest, "serie33.js"), "w") as fh:
        fh.write("// Generado por codigo/scripts/exportar_simplificada_js.py (serie 33: ADR, MRMT semi y MRMT bloque, carga en P1; preliminar,"
                 " sin χ < 1e-4). No editar a mano.\n")
        fh.write("export const SERIE33 = " + json.dumps(s33, separators=(",", ":"), ensure_ascii=False) + ";\n")
    print("serie33.js: " + ", ".join(f"{m} {len(v['principal']['historia'])}/{len(v['reinicio25']['historia'])}/{len(v['zp200']['historia'])}" for m, v in s33.items()))
    c = campos_js()
    if c:
        ruta = os.path.join(dest, "camposBloque.js")
        with open(ruta, "w") as fh:
            fh.write("// Generado por codigo/scripts/exportar_simplificada_js.py desde data/output/simplificada/*.npz "
                     "(MRMT por bloques, FEniCSx, configuración de la optimización). No editar a mano.\n")
            fh.write("export const CAMPOS = " + json.dumps(c, separators=(",", ":")) + ";\n")
        print(f"camposBloque.js: {', '.join(c)} ({os.path.getsize(ruta) / 1e6:.1f} MB)")
    a = anim_js()
    if a:
        ruta = os.path.join(dest, "animBloque.js")
        with open(ruta, "w") as fh:
            fh.write("// Generado por codigo/scripts/exportar_simplificada_js.py desde data/output/simplificada/*.npz: ráster de todos los "
                     "cuadros (RLE en base64, 0 = fuera del dominio) para la animación continua. No editar a mano.\n")
            fh.write("export const ANIM = " + json.dumps(a, separators=(",", ":")) + ";\n")
        cuadros = ", ".join(f"{k} ({len(v['t_h'])} cuadros)" for k, v in a.items())
        print(f"animBloque.js: {cuadros} ({os.path.getsize(ruta) / 1e6:.1f} MB)")
