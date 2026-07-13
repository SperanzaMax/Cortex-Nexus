# Experimento 3 — ¿momento + olvido (Titans) sirven en horizontes con obsolescencia?

**Fecha:** 2026-07-13 · **Hardware:** CPU (JAX 0.10.2) · **Semilla:** 0 · **Protocolo:** mismo train que Exp2
(sobrescritura EN distribución). Eval extra `stream` con obsolescencia: `gen_stream(blocks=4, n_block=16)`,
T=162 — cada clave se escribe 2 veces; hay que retener 32 asociaciones vigentes y DESCARTAR 32 obsoletas;
la query pide el **último** valor escrito. Datos crudos en `results_exp3/*.json`.

## Hipótesis (P4 revisada)

El olvido adaptativo paga cuando la información vieja **ESTORBA**. Predicción: en un flujo donde las claves
se re-escriben (obsolescencia real), titans (momento + olvido) debería superar a delta.

## Resultados

| Variante | Recall carga 16 | Recall carga 64 (4× OOD) | Sobrescritura actualizadas | **stream A→B→A (obsolescencia)** |
|---|---|---|---|---|
| linear | 99.5 % | 90.9 % | 95.2 % | 69.1 % |
| delta | 99.7 % | 62.6 % | 99.9 % | **90.1 %** |
| titans | 99.5 % | 58.3 % | 99.8 % | 87.1 % |

## Lectura (según criterio pre-decidido en el HANDOFF)

**Criterio:** titans > delta + 3 puntos en `stream` → P4 revive; si no, P4 queda falsada también con
obsolescencia y lo reportamos igual.

- **titans (87.1%) NO supera a delta (90.1%): queda 3.0 puntos POR DEBAJO.** **P4 falsada de nuevo**, ahora
  incluso en su territorio teórico (obsolescencia/streaming). El momento de sorpresa + olvido adaptativo no
  aporta a esta escala; la regla delta pura ya descarta lo obsoleto por su término de corrección de error
  `(v − S·k)`: reescribir una clave con valor nuevo *es* un evento de sorpresa que sobrescribe. Añadir
  olvido explícito no mejora — a esta escala, lo empeora levemente.
- **La acumulación (linear) es la peor en obsolescencia (69.1%)**, consistente con la hipótesis: al sumar
  Hebbianamente sin restar, la escritura vieja *estorba* y contamina la lectura de la clave vigente. El
  problema de la obsolescencia es real; lo que no lo resuelve mejor que delta es el olvido adaptativo.
- **Nota honesta (no ocultada):** con este train, linear gana capacidad bruta a carga 64 (90.9%) por encima
  de delta/titans (62.6% / 58.3%). El cambio de distribución de entrenamiento reordena la capacidad OOD; no
  se debe promediar con Exp1 (protocolos distintos). El hallazgo de Exp3 es sobre `stream`, no sobre
  capacidad bruta.

## Conclusión

P4 queda **falsada también con obsolescencia** a esta escala (117k params, T≤162, 1 semilla). La corrección
de error de la regla delta ya cubre el descarte de asociaciones obsoletas; el momento + olvido adaptativo de
Titans no compra ventaja aquí. Su territorio, si existe, son horizontes mucho más largos que los que esta
escala puede testear (declarado como limitación).

## Figuras

`fig_exp3_capacidad.png` · `fig_exp3_stream.png` (eje Y 0–100). Regeneradas con `plots_exp3.py`.
