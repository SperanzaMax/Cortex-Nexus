# Experimento 2 — ¿el fallo de softmax en sobrescritura es de la atención o de NoPE?

**Fecha:** 2026-07-13 · **Hardware:** CPU (JAX 0.10.2) · **Semilla:** 0 · **Protocolo:** entrenamiento con
sobrescritura EN distribución (mitad de los pasos `gen_overwrite(n=12, r=6)`, T=50; mitad `gen_batch`,
n∼U[2,16]). 2500 steps con early-stop. Datos crudos en `results_exp2/*.json`.

## Hipótesis a separar

En Exp1, softmax logró **48.3%** en sobrescritura (probe OOD). Podía ser (a) límite intrínseco de la
atención, o (b) artefacto de no tener codificación posicional (sin posición no hay noción de "último").
Predicción registrada: con RoPE sube a >90% → sería (b).

## Resultados

| Variante | Recall carga 16 (in-dist) | Recall carga 64 (4× OOD) | Sobrescritura actualizadas | Sobrescritura intactas |
|---|---|---|---|---|
| softmax (NoPE) | 100.0 % | **99.9 %** | **99.0 %** | 100.0 % |
| softmax + RoPE | 99.8 % | 70.1 % | 99.8 % | 99.5 % |
| delta | 99.7 % | 62.6 % | 99.9 % | 99.1 % |

## Lectura (según criterios pre-decididos en el HANDOFF)

- **El criterio que se cumplió: softmax (NoPE) ahora también >90% en actualizadas (99.0%).** El fallo del
  Exp1 **no era de arquitectura ni de NoPE: era de distribución.** Softmax nunca había *entrenado* con
  sobrescritura; el 48.3% era un artefacto de evaluar OOD algo que el modelo jamás vio. Entrenado en
  distribución, la atención sin posición resuelve la sobrescritura sin problema. **Esto corrige la lectura
  de P5 del Exp1** ("softmax no puede sobrescribir por falta de señal de recencia con NoPE"): sí puede, si
  la tarea está en su distribución de entrenamiento.
- **RoPE no era necesario para corregir** (softmax_rope = 99.8% ≈ softmax NoPE = 99.0% en actualizadas). La
  predicción "RoPE sube a >90% y NoPE sigue <60%" quedó falsada: NoPE también sube a >90%.
- **RoPE cuesta capacidad en extrapolación de longitud** (reportado, no ocultado): softmax_rope cae a
  **70.1%** a carga 64 (T≈194 ≫ T_train=50), mientras softmax NoPE mantiene **99.9%**. RoPE ata el
  direccionamiento a posiciones absolutas vistas en entrenamiento; NoPE, al direccionar por contenido,
  extrapola casi sin pérdida. Es el trade-off esperado de RoPE fuera de su rango de longitudes.

## Conclusión

El "fallo de softmax en sobrescritura" del Exp1 era un **artefacto de distribución**, no un límite de la
atención ni de NoPE. La codificación posicional (RoPE) no hace falta para corregir sobrescritura y, de
hecho, degrada la extrapolación de longitud. Corrección registrada del Exp1.

## Figuras

`fig_exp2_capacidad.png` · `fig_exp2_sobrescritura.png` (eje Y 0–100; línea roja = 48.3% de Exp1 como
referencia). Regeneradas con `plots_exp2.py`.
