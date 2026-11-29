# Serie 34: optimización del modelo MRMT por bloques, de la corrida a la presentación

Diseño del 27-nov-2026, tras la serie 33 (cola_bloque.py, terminada el 27-nov 13:36). Solo MRMT por bloques con
elementos finitos (FEniCSx), configuración `nitrato_vscale_malla_eje_g1_prom` salvo la corrección de la ondulación.

## Lo que mostró la serie 33

- Las tres corridas (principal desde z_p⁰ = −600 m, reinicio desde el iterado 25 y arranque desde −200 m) congelaron z_p
  muy pronto en −415.4, −405.5 y −417.6 m y siguieron moviendo solo los caudales; χ saltaba ×10–50 cada vez que z_p se movía
  unas décimas de metro; ninguna llegó a χ < 10⁻⁴.
- Barrido fino de Ĵ(z_p) con los caudales fijos (simplificada/barrido_fino*.jsonl): mínimos locales en −415.4 y −414.2 m y un
  quiebre de J_m cerca de −414.75 m (pendiente ±1.4·10⁻⁴ por metro): Ĵ discreto no es suave en z_p a escala de la malla.
- Verificación del gradiente en la configuración real: al azar, O(δ²); en −∇Ĵ (72 % z_p), residuo ≈ 3·10⁻³ que no baja con δ.
- El «reinicio desde el iterado 25» no podía repetir la trayectoria: perdía la BFGS, μ, Δ y la penalización.

## Objetivo de cada corrida

| Id | Corrida | Objetivo | Criterio de éxito |
|---|---|---|---|
| D | Diagnóstico de la ondulación (barrido sin recorte C ≥ 0) | saber si los quiebres vienen del recorte o de la malla | Ĵ(z_p) suave sin recorte ⇒ recorte |
| B | Barrido fino Ĵ(z_p), configuración corregida | comprobar que la corrección quita la ondulación | sin mínimos locales a menos de 2 m |
| V | Verificación direccional del gradiente (al azar, −∇Ĵ, z_p pura; δ = 10⁻², 3·10⁻³, 10⁻³) | adjunto = derivada del Ĵ discreto en la configuración corregida | e baja ≈ δ² (÷11 entre 10⁻² y 3·10⁻³) o queda en el redondeo |
| R1 | Optimización principal desde u⁰ (z_p⁰ = −600 m) guardando el estado completo | el óptimo de referencia | χ < 10⁻⁴ (o 100 iteraciones, informado) |
| R2 | Reanudación exacta desde la iteración 25 de R1 | consistencia: misma secuencia, mismo óptimo | iterados idénticos a los de R1 hasta el final |
| R3 | Optimización desde z_p⁰ = −200 m (mismos caudales iniciales) | el óptimo no depende del arranque (R1 y R3 lo encierran por arriba y por abajo) | |z_p − z_p(R1)| ≤ 1 m y |ΔĴ|/Ĵ ≤ 10⁻³ |
| C | Campos: estado y cinco adjuntos en u⁰; estado en el óptimo de R1 | láminas 9, 18 y 22 | — |

Orden: D → (corrección) → B y V en paralelo → si pasan, R1 y R3 en paralelo, R2 cuando R1 registra su iteración 25 →
C con el óptimo de R1 → exportación y presentación. Si B o V fallan, se detiene la cola y se informa antes de optimizar.

## Diagnóstico de la ondulación (D, 27-nov)

- Sin el recorte C ≥ 0 (simplificada/barrido_sinrecorte*.jsonl), Ĵ es idéntico en 8 cifras y min C = −8·10⁻¹⁴: el recorte no
  actúa y no es la causa.
- La pendiente de J_m oscila con periodo ≈ 1.2 m (la malla del eje es de 1 m) entre 6.3 y 9.1·10⁻⁴ por metro, mientras la de
  J_inst + J_op es −7.8·10⁻⁴ por metro: la pendiente total oscila alrededor de cero y aparecen mínimos locales.
- Con la carga en P2 (u = −K∇h lineal a trozos en lugar de constante por triángulo; simplificada/barrido_h2_*.jsonl) la
  pendiente de J_m queda entre 7.63 y 7.89·10⁻⁴ por metro: la oscilación baja 11 veces y Ĵ varía ~10⁻⁶ en los 2 m.
  Corrección elegida: `config/nitrato_vscale_malla_eje_g1_prom_h2.json` (la de la serie 33 con "grado_h": 2).
- Barrido grueso con P2 (−440 a −390 m cada 5 m) para la curvatura a gran escala: simplificada/barrido_h2grueso_*.jsonl.

## Reanudación exacta (R2)

`funtions/reanudar_trust_constr.py` guarda en cada iteración el punto, la matriz BFGS, la marca de primera iteración, el último
punto evaluado (ScalarFunction actualiza la BFGS también en los pasos rechazados), μ, la tolerancia del subproblema, el radio
y la penalización; al reanudar los restaura (radio y penalización solo en el primer subproblema). Probado en
`tests/test_reanudar_trust_constr.py`: desde las iteraciones 3, 10, 20, 35 y 50 de una corrida con 28 rechazos o cambios de μ
y 13 valores de μ, la secuencia reanudada es idéntica bit a bit; la reanudación ingenua (BFGS nueva, μ = 10⁻⁴, Δ = 0.05) se
separa 1.4·10⁻² en x. En el optimizador del acuífero con horizonte corto (5 pasos, carga en P2; corridas p1 y p2 en
optimizacion_prueba_reanudar_h2/) la reanudación desde la iteración 8 repitió exactamente las iteraciones 8–13, incluida una
sin movimiento: la LU de PETSc es determinista.

Uso: `optimizar_nitrato … --estado=1` guarda `<nombre>_estado/itNNN.npz`; `--restaurar=<…>/it025.npz` reanuda.

## Parada solo por χ < 10⁻⁴ (28-nov)

R3 convergió (χ = 8.2·10⁻⁵ en la iteración 77); R1 llegaba a su tope de 100 iteraciones con χ ≈ 5·10⁻⁴. Pedido del usuario:
R1 sigue hasta cumplir la condición, no por el número de iteraciones. Como el tope no se puede cambiar en una corrida en
marcha, R1 y R2 se continúan al llegar a él con una reanudación exacta desde su último estado (`r1_sigue`, `r2_sigue`;
`--maxiter=1000`: tope acumulado, solo red de seguridad). La prueba ampliada (corrida con tope 30 continuada con el tope de
la original) coincide bit a bit con la corrida sin tope: la continuación es la misma corrida que si nunca hubiera tenido tope.
Antes de continuar R2 la cola compara el estado completo de R2 y R1 en la iteración 100 (iguales en la 25 y la 39). Los
campos del óptimo se calculan con el último iterado de R1 o de su continuación; la exportación une cada corrida con la suya.
Corrección de paso: el estado guardado lleva el tope acumulado (antes, el restante de la corrida reanudada).

## Presentación (versión simplificada, presentaciones/avance1-doc-simplificada)

28-nov: revisión de la presentación (rama `simplificada-rev2`; copia de seguridad: etiqueta `simplificada-v01-28nov-antes-revision`).
Las láminas de campos y de adjuntos pasan a animaciones continuas y sincronizadas (un reloj por lámina, lienzos que
interpolan entre cuadros guardados): `exportar_simplificada.py` guarda ahora un cuadro cada 2 pasos (CADA = 2, más el primero:
37 cuadros; antes 6) y `exportar_simplificada_js.py` exporta además `animBloque.js` (ráster 320 × 96 de cada cuadro, 8 bits en la
escala del campo, RLE en base64). El `inicial.npz` anterior (12 cuadros) queda como `inicial_cada6.npz`; la cola recalculó
`campos_inicial` con el nuevo CADA (18:47–19:00).

`scripts/exportar_simplificada.py js` con los resultados de R1 (y R2, R3 en la consistencia): láminas 3 (estado), 13 y 17
(sensibilidad y verificación), 18 (adjuntos), 21 (convergencia de R1 con R2 y R3 superpuestas), 22 (efecto físico del óptimo) y
23 (cierre). Compilar, revisar las 25 láminas en claro y oscuro, publicar.

## Resultado (29-nov)

R1 (`r1` + `r1_sigue`) se detuvo por χ = 7.8·10⁻⁵ < 10⁻⁴ en el iterado 176 (77 de la continuación, 01:11): Ĵ = 0.4462169,
z_p = −415.945 m (J₁ 0.10654, J₂ 0.15410, J₃ 0.18558). R2 (`r2` + `r2_sigue`) terminó en el mismo iterado con máx |Δx| = 0:
la reanudación exacta reproduce la corrida. R3 (desde −200 m, 77 iteraciones): Ĵ = 0.4462138, z_p = −414.855 m; frente a R1,
|Δz_p| = 1.09 m (el criterio de 1 m se excede por 0.09 m), |ΔĴ|/Ĵ = 7·10⁻⁶ (criterio 10⁻³ cumplido), caudales a 0.09 % como
máximo (0.02 % en norma). R3 queda 3·10⁻⁶ por debajo de R1; con Ĵ'' ≈ 3.3·10⁻⁶ /m², 1.09 m equivalen a ~2·10⁻⁶ en Ĵ: a esa
escala z_p no está determinado y las dos corridas son el mismo óptimo dentro de la tolerancia de χ. Los términos sí se
reparten distinto (J₁ +0.8 %, J₂ −0.3 % en R3): la profundidad intercambia calidad por instalación. campos_optimo y la
exportación a la presentación, 01:16–01:39.

## Barrido en δ de la verificación del gradiente (29-nov)

Pedido del usuario: tomar la proyección del gradiente adjunto en la dirección al azar como verdadera y medir
e(δ) = |D_δ − ∇Ĵ·d| contra δ (D_δ cociente centrado). Se añadieron δ = 0.3, 0.1, 0.03, 10⁻³, 3·10⁻⁴ y 10⁻⁴ a los dos del 27-nov
(`exportar_simplificada.py verificar inicial … azar δ`, logs 46_verif_azar_*). Resultado: e = 1.24e-5, 1.25e-5, 8.3e-6, 9.0e-7,
7.2e-7, 1.04e-7, 9.6e-9, 9.6e-10; pendiente 1.8, 2.0 y 2.1 para δ ≤ 10⁻³ (desacuerdo relativo 8·10⁻⁸ con δ = 10⁻⁴). El «residuo de
~10⁻⁴ que no baja con δ» del 27-nov era la zona δ ≥ 3·10⁻³, donde el cociente ya no sigue δ² (0.3 y 0.1 dan la misma diferencia):
el adjunto es la derivada del Ĵ discreto. Causa de la no suavidad a escalas grandes sin comprobar (hipótesis: recorte C ≥ 0 del
directo, que el adjunto no deriva).
