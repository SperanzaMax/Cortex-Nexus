# Programa VIGÍA — Variables Internas Gratuitas: Instrumentación y Alarma
## Carta de programa v0.1 — borrador para discusión (NO es un preregistro)

**Tesis.** Las arquitecturas modernas computan, como subproducto de su operación normal, señales
internas escalares que pueden ser (i) gratuitas, (ii) predictivas de modos de falla específicos y
(iii) accionables. TELAR-02 estableció la primera instancia rigurosa: la sorpresa de la regla delta
anticipa el colapso por saturación vía estadísticos de nivel, y estructuralmente *no puede* ser
anticipado por estadísticos de estructura de fluctuación. VIGÍA generaliza: construir y poner a
prueba el mapa familia-de-señal × familia-de-falla, con una teoría que predice qué celdas pueden
funcionar y cuáles no.

**Posicionamiento (la bandera).** La literatura vecina — detección de OOD por señales internas,
detección de alucinación por estados internos, cuantificación de incertidumbre — hace *detección*:
identifica la falla cuando ocurre o después. VIGÍA hace **anticipación**: adelanto positivo
λ = (T_c − T_a)/T_c antes de la falla, con señales que ya están computadas. Anticipar ≠ detectar.
El adelanto λ es la métrica primaria del programa; la gratuidad es la restricción de diseño.

---

## Principio teórico central (falsable)

La capacidad de aviso de una señal está determinada por el par
**(mecanismo dinámico de la falla, clase estadística del indicador)** — no por la identidad de la
señal.

| Mecanismo de falla | Clase que avisa (predicción) | Clase muda o anti (predicción) |
|---|---|---|
| Bifurcación (pérdida de estabilidad) | estructura de fluctuación (AC1, enrojecimiento, var. detrendada) | — |
| Saturación / deriva (acumulación sin pérdida de estabilidad) | nivel medio (nivel, varianza cruda) | estructura de fluctuación (muda o anti-señal) |
| Obsolescencia / shift de entrada | nivel; estructura según acople | a derivar en WS-T1 antes de medir |
| Retroalimentación autoregresiva (colapso de modo) | candidata a bifurcación efectiva | a derivar en WS-T1 antes de medir |

TELAR-02 es la primera fila verificada (saturación), con control positivo de pliegue.
Contexto teórico a desarrollar en WS-T1: en memorias de atractores (Hopfield, AGS α_c ≈ 0.138) el
límite de capacidad **sí** es transición de fase; en memoria streaming de escritura lineal no lo es.
La taxonomía debe explicar ambos casos con el mismo lenguaje.

## Criterios formales — las cuatro propiedades

- **P1 Gratuidad:** subproducto del cómputo normal; sin pasadas extra; sobrecarga medida < 1% FLOPs.
- **P2 Predictividad:** AUROC y λ sobre umbrales preregistrados en semillas retenidas, con control
  positivo, control negativo (flujo sin falla) y señal placebo (barajada) para calibrar FPR.
- **P3 Accionabilidad:** una intervención cerrada sobre la señal mejora una métrica de resultado
  preregistrada a FLOPs iguales.
- **P4 Honestidad (anti-Goodhart):** la señal permanece calibrada bajo presión de optimización.
  Brecha de Goodhart ΔG = degradación de la calidad de alarma cuando el sensor entra al grafo de
  gradiente, versus sensor separado ("computada pero no entrenada").

## Inventario inicial de señales (S) — todas medibles en CPU

- S1 sorpresa s_t de la regla delta [establecida en TELAR-02]
- S2 ‖W‖_F y su tasa de crecimiento (pesos rápidos)
- S3 rango efectivo / razón de participación de W; d_eff del espectro de claves (puente con WS-D)
- S4 entropía de atención por cabeza (softmax)
- S5 estadísticos de KV-cache: deriva de normas, redundancia coseno entre claves
- S6 margen log-prob y entropía de la distribución del próximo token
- S7 entropía de ruteo y desbalance de carga (MoE chico; extensión opcional)

Cada señal se descompone en sus dos lecturas — **nivel** y **estructura de fluctuación** — que es la
partición de TELAR-02 elevada a plantilla del programa.

## Banco de fallas (F) — inducibles, con tiempo de falla verdadero y flujo control sin falla

- F1 saturación de capacidad [SIM-1; establecida]
- F2 obsolescencia de claves [R6; establecida]
- F3 context rot: degradación por inyección de distractores en tareas tipo MQAR extendidas
- F4 **micro-alucinación**: recuperación incorrecta con confianza alta en MQAR — la verdad es
  conocida, así que la falla se operacionaliza sin jueces ni LLM evaluador
- F5 colapso de modo: LM chico a nivel de caracteres con retroalimentación autoregresiva
- F6 shift de distribución a mitad de flujo (cambio de la distribución de claves)

Cada falla requiere: protocolo de inducción determinista (seeds 0–19, calibración/retenidas),
tiempo de falla con verdad conocida, y flujo control emparejado sin falla. El banco es un
entregable citable por sí mismo.

## La jugada metodológica central: la matriz preregistrada

Antes de correr, se preregistra la predicción **AVISA / MUDA / ANTI** para cada celda (señal ×
falla × clase estadística), derivada del principio teórico. El resultado titular del programa no es
un survey: es el **puntaje de la teoría** — celdas predichas correctamente sobre el total, con
regla de puntuación congelada de antemano. Vocabulario de veredictos por celda:
CONFIRMADA / REFUTADA / AMBIGUA; gates: PASA / FALLA. Hashes SHA-256 y enmiendas append-only
(Regla 0.1 heredada de TELAR).

## Workstreams

- **WS-T0 Verificación bibliográfica** (obligatoria antes de reclamar novedad): OOD por señales
  internas (softmax confidence, energía, Mahalanobis), alucinación por estados internos (entropía
  semántica, sondas de representación), cuantificación de incertidumbre, EWS en dinámica de
  entrenamiento. Salida: `NOVELTY.md` con citas y la delimitación exacta: la combinación
  gratuidad + adelanto + taxonomía dinámica + anti-Goodhart como territorio no reclamado.
- **WS-T1 Teoría:** derivar las predicciones por celda; formalizar la taxonomía; el contraste
  atractores vs streaming.
- **WS-T2 Banco de fallas:** implementar F3–F6 con la disciplina de SIM-1.
- **WS-T3 Matriz empírica:** barrido preregistrado con la cadena estadística de TELAR-02
  (CUSUM + κ-σ; AUROC; λ; Holm–Bonferroni por familia; bootstrap por semilla).
- **WS-T4 Honestidad:** compuertas entrenadas que consumen la señal; medir ΔG; poner a prueba el
  diseño "sensor fuera del grafo de gradiente". Incluye la pregunta Titans: ¿la compuerta aprendida
  sigue siendo un sensor honesto de presión de memoria, o suprime la alarma en vez de la falla?
- **WS-T5 Runtime:** demostrador mínimo monitor → controlador → homeostasis sobre un modelo
  entrenado chico (converge con WS-C y WS-D de TELAR).

## Gates

- **G1 Generalidad:** al menos UNA señal ≠ sorpresa cumple P1+P2 con controles en al menos una
  falla ≠ saturación. Si ninguna: el reclamo de generalidad cae y se publica el negativo.
- **G2 Teoría:** el puntaje de la matriz supera el azar con la regla preregistrada. Si no, la
  taxonomía se reporta refutada.
- **G3 Puente (= WS-D):** los resultados clave de SIM-1 sobreviven en capa entrenada. Sin G3, el
  programa no escala reclamos más allá del juguete.
- **G4 Goodhart:** ΔG es medible y con el signo predicho (el sensor dentro del grafo se degrada más).

## Primer experimento — VIGÍA-01 (converge con WS-D)

DeltaNet chico entrenado sobre MQAR (escala TELAR-01, JAX/CPU). Señales: S1, S3, S4, cada una en
nivel y fluctuación. Fallas: F1 y F2 inducidas en inferencia. Predicciones preregistradas por celda
más la conjetura d_eff para la tasa de contracción: r = ηβ(2−ηβ)/(2·d_eff). Un solo experimento
responde dos preguntas: ¿sobrevive el mecanismo al entrenamiento? y ¿generaliza la partición
nivel/fluctuación a señales nuevas?

## Papers proyectados

- **Paper A:** marco + banco de fallas + primera matriz (VIGÍA-01/02).
- **Paper B:** honestidad y anti-Goodhart (WS-T4).
- **Paper C:** runtime homeostático (WS-T5, con el governor de WS-C).

## Relación con los programas existentes

TELAR sigue siendo el telar de la memoria (arquitectura) y conserva su numeración; TELAR-03 queda
reservado para el diagrama de fases si se decide correrlo. Cortex-Nexus es la capa conductual
(señales externas que modulan comportamiento). VIGÍA es el paraguas que los une: variables internas
funcionales, medidas y usadas con honestidad. TELAR-02 queda como caso fundacional del programa.

## Riesgos declarados

- **R1** Literatura vecina grande (OOD, alucinación): mitigación WS-T0 + posicionamiento
  anticipación-vs-detección.
- **R2** La alucinación real excede la escala CPU: mitigación F4 (micro-alucinación con verdad
  conocida); no reclamar más allá de lo medido.
- **R3** Goodhart del propio programa (ajustar celdas hasta que confirmen): mitigación, matriz
  congelada antes de correr, hashes, enmiendas append-only.
