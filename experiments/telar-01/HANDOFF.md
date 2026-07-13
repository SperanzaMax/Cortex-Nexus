# HANDOFF — Tareas para modelo liviano (Sonnet/Haiku)

Contexto: Experimento 1 (Telar) terminado. Resultados en `README.md`. Las decisiones de
diseño de los seguimientos ya están tomadas acá. **Tu trabajo es ejecutar, no rediseñar.**

## Reglas (leer primero)

1. NO cambiar hiperparámetros, arquitectura ni protocolo. Si algo falla, reportar el error
   textual y frenar; no improvisar arreglos de diseño.
2. Correr todo en primer plano (los procesos en background mueren entre llamadas).
3. Presupuesto por corrida: si un entrenamiento supera 8 min de pared, abortar y reportar.
4. Al terminar cada tarea: regenerar figuras con `plots.py` adaptado, actualizar la tabla de
   resultados, y NO tocar los JSON del Experimento 1 (son el registro histórico).

---

## TAREA A — Experimento 2: ¿el fallo de softmax en sobrescritura es de la atención o de NoPE?

**Hipótesis a separar:** en Exp1, softmax logró 48.3% en sobrescritura. Puede ser (a) límite
intrínseco de la atención, o (b) artefacto de no tener codificación posicional (sin posición
no hay noción de "último"). Predicción registrada: con RoPE sube a >90% → era (b).

### A.1 — Agregar variante `softmax_rope` en `telar_mqar.py`

Agregar esta función arriba de `mixer`:

```python
def rope(x, theta=10000.0):            # x: (B,H,T,DH), DH par
    B, Hh, T, Dh = x.shape
    half = Dh // 2
    freqs = 1.0 / (theta ** (jnp.arange(half) / half))
    ang = jnp.arange(T)[:, None] * freqs[None, :]        # (T, half)
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
```

En `mixer`, cambiar la condición softmax a `if kind in ('softmax', 'softmax_rope'):` y,
dentro de esa rama, antes de calcular `att`, insertar:

```python
        if kind == 'softmax_rope':
            q, k = rope(q), rope(k)
```

Agregar `'softmax_rope'` a los `choices` del argparse. En `init_params` y en `evaluate` no
hay que tocar nada (softmax_rope usa las mismas ramas que softmax; en `evaluate`, la condición
de sorpresa ya lo excluye).

### A.2 — Entrenamiento con sobrescritura EN distribución

En `train`, reemplazar el bloque de generación de datos del loop por:

```python
        if s % 2 == 0:
            x, y, _ = gen_overwrite(rng, batch, n=12, r=6)      # T = 50
        else:
            n = int(rng.integers(2, 17))
            x, y = gen_batch(rng, batch, n)                      # T <= 50
        xp = np.full((batch, 50), PAD, np.int32); yp = np.full((batch, 50), -100, np.int32)
        xp[:, :x.shape[1]] = x; yp[:, :y.shape[1]] = y
```

(`gen_overwrite(n=12, r=6)` da T = 2·18 + 2 + 12 = 50: entra justo en el pad de 50.)

### A.3 — Correr y reportar

```
python3 telar_mqar.py --kind softmax      --steps 2500 --out results_exp2
python3 telar_mqar.py --kind softmax_rope --steps 2500 --out results_exp2
python3 telar_mqar.py --kind delta        --steps 2500 --out results_exp2
```

Entregar tabla: capacidad a carga 16 y 64 + sobrescritura (actualizadas/intactas) por variante.
**Criterios de lectura (ya decididos):**
- softmax_rope > 90% en actualizadas Y softmax (NoPE) sigue <60% → el fallo era posicional.
- softmax (NoPE) ahora también >90% (porque entrenó con sobrescritura) → el fallo era de
  distribución, no de arquitectura: reportarlo como corrección del Exp1.
- softmax_rope pierde capacidad a carga 64 (T=194 >> T_train=50) → esperado por extrapolación
  de RoPE; reportar el número, no ocultarlo.

## TAREA B — Experimento 3: ¿momento+olvido (titans) sirven en horizontes con obsolescencia?

**Hipótesis (P4 revisada):** el olvido adaptativo paga cuando la información vieja ESTORBA.

### B.1 — Nuevo generador en `telar_mqar.py`

```python
def gen_stream(rng, B, blocks=4, n_block=16):
    """blocks bloques de n_block pares. Desde el bloque 2, cada bloque REUTILIZA las claves
    del bloque j-2 con valores nuevos. Queries al final: las claves de los últimos 2 bloques;
    target = último valor escrito. Total eventos E = blocks*n_block."""
    E = blocks * n_block
    nq = 2 * n_block
    T = 2 * E + 2 + nq
    keys2 = np.argsort(rng.random((B, NK)), axis=1)[:, :2 * n_block]   # pool de 2 bloques
    ek = np.concatenate([keys2[:, :n_block], keys2[:, n_block:]] * (blocks // 2), axis=1)
    ev = rng.integers(0, NV, size=(B, E))
    x = np.full((B, T), PAD, np.int32); y = np.full((B, T), -100, np.int32)
    x[:, 0] = BOS
    x[:, 1:2 * E + 1:2] = K0 + ek
    x[:, 2:2 * E + 2:2] = V0 + ev
    x[:, 2 * E + 1] = SEP
    final = ev[:, -nq:]                                  # últimos 2 bloques = valor vigente
    qkeys = ek[:, -nq:]
    perm = np.argsort(rng.random((B, nq)), axis=1)
    x[:, 2 * E + 2:] = K0 + np.take_along_axis(qkeys, perm, axis=1)
    y[:, 2 * E + 2:] = V0 + np.take_along_axis(final, perm, axis=1)
    return x, y
```

(Con blocks=4, n_block=16: cada clave se escribe 2 veces; hay que retener 32 asociaciones
vigentes y DESCARTAR 32 obsoletas. T = 162.)

### B.2 — Eval extra

En `evaluate`, después del loop de capacidad, agregar:

```python
    accs = []
    for _ in range(4):
        x, y = gen_stream(rng, 64)
        logits, _ = fwd(params, jnp.array(x))
        m = y >= 0
        accs.append(((np.array(logits.argmax(-1)) == np.where(m, y, 0)) * m).sum() / m.sum())
    out['stream'] = float(np.mean(accs))
    print(f'[{kind}] stream A->B->A: {out["stream"]:.3f}', flush=True)
```

### B.3 — Correr (usa los modelos YA entrenados de la Tarea A: mismo protocolo, así que
re-entrenar `linear`, `delta`, `titans` con el train de A.2 y `--out results_exp3`).
**Criterio decidido:** titans > delta + 3 puntos en `stream` → P4 revive; si no, P4 queda
falsada también con obsolescencia y lo reportamos igual.

## TAREA C — Housekeeping (Haiku alcanza)

1. Subir `telar/` como `experiments/telar-01/` al repo Cortex-Nexus (rama nueva, PR, no push
   directo a main).
2. Añadir al README del repo un enlace a este experimento con una línea: "La escritura por
   gradiente no compra capacidad; compra corregibilidad."
3. Si se versiona en Zenodo: nueva versión del DOI existente, no un DOI nuevo.

## Qué NO hacer

- No correr el experimento de 125M acá (no hay GPU; es la fase siguiente, fuera de este
  entorno).
- No "mejorar" las figuras cambiando escalas o recortando ejes: eje Y siempre 0–100.
- No promediar Exp1 con Exp2/3: protocolos distintos, tablas separadas.
