# Telar — Experimento 1: ¿la memoria que aprende a escribir supera a la que acumula?

**Fecha:** 2026-07-13 · **Hardware:** 1 vCPU, 4 GB RAM · **Framework:** JAX 0.10 (CPU) · **Semilla:** 0 (única)
**Protocolo:** predicciones pre-registradas en el encabezado de `telar_mqar.py` *antes* de ejecutar.

## Pregunta

La sesión anterior propuso que la evolución del transformer pasa por reemplazar la memoria que
*almacena* (KV cache, atención lineal) por una memoria que *aprende a escribirse* (regla delta,
Titans). Este experimento aísla y compara las **reglas de escritura**, manteniendo idéntico todo
lo demás (~117k parámetros: d=64, 2 cabezas de d_head=32, 2 bloques, conv causal k=3, sin
codificación posicional).

| Variante | Regla de escritura | Qué representa |
|---|---|---|
| `softmax` | guarda todo, lee con atención exacta | el transformer (techo, O(n²)) |
| `linear` | S += v·kᵀ (Hebbiana) | atención lineal clásica: *acumular* |
| `delta` | S += β·(v − S·k)·kᵀ | DeltaNet: *aprender a sobrescribir* |
| `titans` | M = η·M + θ·(v − S·k)·kᵀ ; S = (1−α)·S + M | las ecuaciones propuestas en la conversación (≡ Titans, Behrouz et al. 2024) |

**Tarea:** MQAR (Arora et al. 2023, arXiv:2312.04927), el diagnóstico estándar del campo para
recall asociativo. Entrenamiento con 2–16 pares clave→valor (T=50); evaluación con 4–64 pares
(hasta ~4× la longitud de entrenamiento). Dos probes fuera de distribución: **sobrescritura**
("la clave K ahora vale V₂; ¿qué devuelve el modelo?") y **sorpresa** (‖v − S·k‖ al escribir).

## Resultados

| Variante | Recall carga 16 (in-dist) | Recall carga 64 (4× OOD) | Sobrescritura (claves actualizadas) |
|---|---|---|---|
| softmax | 99.9 % | **99.8 %** | 48.3 % |
| linear | 99.6 % | 69.7 % | 48.7 % |
| delta | 99.7 % | 67.5 % | **96.4 %** |
| titans | 99.4 % | 66.7 % | 91.5 % |

### Scorecard de predicciones (lo que sobrevivió y lo que no)

- **P1 (softmax ≈ perfecto): superada.** Sin codificación posicional, el direccionamiento por
  contenido extrapola casi sin pérdida a 4× la longitud de entrenamiento (99.8 %).
- **P2 (linear decae con la carga): dirección ✓, magnitud ✗.** Decae monótonamente pero aguanta
  mejor de lo predicho (69.7 % vs. "<60 %").
- **P3 (delta > linear en capacidad): FALSADA.** Con claves únicas no hay nada que sobrescribir:
  delta ≈ linear ≈ titans en capacidad bruta (67–70 % a carga 64). Las tres chocan contra el
  mismo muro: el estado de d_head×d_head por cabeza.
- **P4 (titans ≥ delta a carga alta): falsada a esta escala.** Momento y olvido no aportan en
  horizontes de 200 tokens; su territorio teórico son los horizontes largos y el streaming, que
  esta escala no puede testear.
- **P5 (sobrescritura): el resultado central, y más nítido que la predicción.** La escritura por
  gradiente (delta 96.4 %, titans 91.5 %) corrige asociaciones; la acumulación (linear 48.7 %) y
  la atención sin posición (softmax 48.3 %) no pueden. Softmax ve las dos copias y, sin señal de
  recencia, no sabe cuál es "la última". El error de predicción *es* el mecanismo de corrección.
- **P6 (sorpresa: igual ≪ {primera, nuevo}): parcialmente falsada.** Primera vez > repeticiones
  (2.98 vs 2.40–2.45 en delta), pero el sistema no distingue "repetida con el mismo valor" de
  "repetida con valor nuevo" a esta escala de estado. La señal de sorpresa existe pero es más
  gruesa de lo que la analogía dopaminérgica sugiere.

### Lectura

La tesis "memoria que aprende > memoria que almacena" **era imprecisa y el experimento la
afina**: aprender a escribir no compra *más* memoria — compra memoria **corregible**. La
capacidad bruta la sigue ganando la atención exacta (por eso ningún modelo puro de estado fijo
la destronó); la editabilidad la gana el gradiente. Esta división del trabajo es exactamente la
que la industria convergió a construir: híbridos donde la mayoría de las capas usan reglas
delta (estado editable, costo lineal) y una minoría conserva atención exacta (recall verbatim).
Qwen3.5 (feb 2026) promovió esa receta —Gated DeltaNet 3:1— a su modelo insignia.

## Verificación bibliográfica (hecha hoy, con fuentes)

- **Titans** (Behrouz, Zhong, Mirrokni): arXiv:2501.00663, póster NeurIPS 2025. Las ecuaciones
  usadas acá (momento de sorpresa + olvido adaptativo) coinciden con las del paper.
- **ATLAS / MIRAS** (Google, 2025): arXiv:2505.23735. Generaliza Titans con la "regla Omega"
  (optimizar la memoria sobre ventanas de contexto, no solo online); MIRAS formaliza que estas
  arquitecturas son memorias asociativas optimizando un "sesgo atencional" interno.
- **Híbridos en producción (post-corte de conocimiento, verificado):** Qwen3.5-397B-A17B
  (16-feb-2026) usa Gated DeltaNet + atención completa en proporción 3:1, heredado de
  Qwen3-Next; Kimi Linear usa KDA (variante delta); GLM-5 usa MLA + atención dispersa DSA;
  MiniMax M2.5 volvió a atención completa por confiabilidad. Consenso: *nadie acuerda* la
  arquitectura de atención — la cuestión está abierta, no resuelta.
- **Razonamiento latente:** COCONUT (Hao et al., arXiv:2412.06769, código liberado mar-2026) y
  un subcampo ya con surveys propios (arXiv:2507.06203).
- **MQAR/Zoology** (Arora et al., arXiv:2312.04927): benchmark estándar; la literatura reciente
  confirma que la accuracy de memorias recurrentes cae en el límite de capacidad por cabeza
  (d_head), consistente con nuestro muro en ~32.

## Limitaciones (declaradas, no escondidas)

1 semilla, 117k parámetros, tarea sintética, 1 CPU. Esto testea el **mecanismo** de escritura,
no la arquitectura Telar completa (sin husos multi-escala, sin consolidación offline, sin
razonamiento latente). P4 y P6 requieren horizontes largos que esta escala no alcanza. Los
números absolutos no transfieren a modelos de lenguaje; el *orden relativo* y el contraste
capacidad/corregibilidad son el hallazgo.

## Próximos pasos falsables

1. **Claves repetidas en el entrenamiento** (no solo como probe OOD): ¿softmax con RoPE recupera
   la sobrescritura? Eso separaría "límite de la atención" de "límite de NoPE".
2. **Horizontes largos** (T≥2048, streaming A→B→A): el territorio donde P4 (momento+olvido)
   puede revivir o morir en serio.
3. **Escalar a ~125M** con el protocolo de 3 brazos propuesto en la conversación (GPU alquilada;
   el código de Titans/TTT/Mamba es abierto).

## Archivos

`telar_mqar.py` (experimento completo, predicciones pre-registradas en el encabezado) ·
`plots.py` · `results/*.json` (historiales e métricas crudas) · `fig1_capacidad.png` ·
`fig2_sobrescritura.png` · `fig3_sorpresa.png`
