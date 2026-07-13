"""
TELAR — Experimento 1: ¿La memoria que APRENDE a escribir supera a la que ACUMULA?
===================================================================================
Tarea: MQAR (Multi-Query Associative Recall; Arora et al. 2023, arXiv:2312.04927)
Cuatro mezcladores de secuencia, idéntico backbone (~117k params, d=64, h=2, L=2):

  1. softmax : atención causal exacta (almacena TODO, O(n^2))         [techo]
  2. linear  : atención lineal / escritura Hebbiana  S += v k^T       [acumula]
  3. delta   : regla delta (DeltaNet)  S += beta*(v - S k) k^T        [aprende a sobrescribir]
  4. titans  : delta + momento de sorpresa + decaimiento adaptativo   [ecuaciones propuestas
               M = eta*M + theta*(v - S k) k^T ;  S = (1-alpha)*S + M   en la conversación]

PREDICCIONES PRE-REGISTRADAS (escritas ANTES de correr, 2026-07-13):
  P1  softmax ≈ perfecto en todas las cargas (leve caída <5 pts fuera de longitud
      de entrenamiento, gracias a NoPE + conv corta).
  P2  linear decae monótonamente con la carga; < 60% de accuracy con 64 pares.
  P3  delta > linear para cargas >= 16 pares.
  P4  titans >= delta para cargas >= 32 pares.
  P5  Sobrescritura (probe OOD): delta/titans > 80% en claves actualizadas;
      linear < 40%; softmax incierto (predigo < 60%: sin señal posicional de
      recencia con NoPE).
  P6  Sorpresa (titans, ||v - S k||): repetir-igual << primera-vez ≈ repetir-nuevo.

Entrenamiento: pares n ~ U[2,16] por paso, T=50 fijo. Eval: n en {4,8,16,24,32,48,64}
(24+ = extrapolación de longitud Y de capacidad). 1 semilla (limitación declarada).
Capacidad teórica de memoria recurrente por cabeza: d_head=32 asociaciones.
"""
import argparse, json, time, os
import numpy as np
import jax, jax.numpy as jnp
import optax
from functools import partial

# ---------------- vocab ----------------
NK, NV = 64, 64
K0, V0 = 0, 64
SEP, BOS, PAD = 128, 129, 130
VOCAB = 131
D, H, L, DH = 64, 2, 2, 32
MLP = 4 * D

# ---------------- data ----------------
def gen_batch(rng, B, n):
    """MQAR batch, fixed n pairs. Layout: BOS (k v)*n SEP q*n ; loss on q cols."""
    T = 3 * n + 2
    keys = np.argsort(rng.random((B, NK)), axis=1)[:, :n]          # (B,n) sin repetir
    vals = rng.integers(0, NV, size=(B, n))
    x = np.full((B, T), PAD, dtype=np.int32)
    y = np.full((B, T), -100, dtype=np.int32)
    x[:, 0] = BOS
    x[:, 1:2 * n + 1:2] = K0 + keys
    x[:, 2:2 * n + 2:2] = V0 + vals
    x[:, 2 * n + 1] = SEP
    perm = np.argsort(rng.random((B, n)), axis=1)
    qk = np.take_along_axis(keys, perm, axis=1)
    qv = np.take_along_axis(vals, perm, axis=1)
    x[:, 2 * n + 2:] = K0 + qk
    y[:, 2 * n + 2:] = V0 + qv
    return x, y

def gen_overwrite(rng, B, n=16, r=8):
    """n pares base; luego r eventos que ACTUALIZAN las primeras r claves con valor nuevo.
    Query a las n claves; target = último valor. Devuelve máscara de claves actualizadas."""
    E = n + r
    T = 2 * E + 2 + n
    keys = np.argsort(rng.random((B, NK)), axis=1)[:, :n]
    v1 = rng.integers(0, NV, size=(B, n))
    v2 = (v1[:, :r] + 1 + rng.integers(0, NV - 1, size=(B, r))) % NV   # garantiza distinto
    ek = np.concatenate([keys, keys[:, :r]], axis=1)
    ev = np.concatenate([v1, v2], axis=1)
    x = np.full((B, T), PAD, dtype=np.int32); y = np.full((B, T), -100, dtype=np.int32)
    x[:, 0] = BOS
    x[:, 1:2 * E + 1:2] = K0 + ek
    x[:, 2:2 * E + 2:2] = V0 + ev
    x[:, 2 * E + 1] = SEP
    final = v1.copy(); final[:, :r] = v2
    perm = np.argsort(rng.random((B, n)), axis=1)
    x[:, 2 * E + 2:] = K0 + np.take_along_axis(keys, perm, axis=1)
    y[:, 2 * E + 2:] = V0 + np.take_along_axis(final, perm, axis=1)
    upd = np.take_along_axis(np.arange(n)[None, :].repeat(B, 0) < r, perm, axis=1)
    return x, y, upd

def gen_surprise(rng, B, n=16, rs=4, rn=4):
    """n pares base + rs repetidos con MISMO valor + rn repetidos con valor NUEVO.
    Sin queries: medimos ||v - S k|| en la posición del token de valor de cada evento."""
    E = n + rs + rn
    T = 2 * E + 2
    keys = np.argsort(rng.random((B, NK)), axis=1)[:, :n]
    v1 = rng.integers(0, NV, size=(B, n))
    ks = keys[:, :rs]; vs = v1[:, :rs]                                  # mismo valor
    kn = keys[:, rs:rs + rn]
    vn = (v1[:, rs:rs + rn] + 1 + rng.integers(0, NV - 1, size=(B, rn))) % NV
    ek = np.concatenate([keys, ks, kn], axis=1)
    ev = np.concatenate([v1, vs, vn], axis=1)
    x = np.full((B, T), PAD, dtype=np.int32)
    x[:, 0] = BOS
    x[:, 1:2 * E + 1:2] = K0 + ek
    x[:, 2:2 * E + 2:2] = V0 + ev
    x[:, 2 * E + 1] = SEP
    vpos = 2 + 2 * np.arange(E)          # posiciones de tokens de valor
    groups = np.array([0] * n + [1] * rs + [2] * rn)   # 0 primera, 1 rep-igual, 2 rep-nuevo
    return x, vpos, groups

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

# ---------------- model ----------------
def glorot(key, shape):
    lim = np.sqrt(6 / (shape[-2] + shape[-1]))
    return jax.random.uniform(key, shape, minval=-lim, maxval=lim)

def init_params(seed, kind):
    ks = jax.random.split(jax.random.PRNGKey(seed), 64); i = iter(range(64))
    p = {'emb': jax.random.normal(ks[next(i)], (VOCAB, D)) * 0.02,
         'ln_f': {'g': jnp.ones(D), 'b': jnp.zeros(D)},
         'head': {'w': glorot(ks[next(i)], (D, VOCAB)), 'b': jnp.zeros(VOCAB)},
         'blocks': []}
    for _ in range(L):
        blk = {'ln1': {'g': jnp.ones(D), 'b': jnp.zeros(D)},
               'ln2': {'g': jnp.ones(D), 'b': jnp.zeros(D)},
               'conv': {'w': jax.random.normal(ks[next(i)], (D, 3)) * 0.3, 'b': jnp.zeros(D)},
               'q': glorot(ks[next(i)], (D, D)), 'k': glorot(ks[next(i)], (D, D)),
               'v': glorot(ks[next(i)], (D, D)), 'o': glorot(ks[next(i)], (D, D)),
               'm1': {'w': glorot(ks[next(i)], (D, MLP)), 'b': jnp.zeros(MLP)},
               'm2': {'w': glorot(ks[next(i)], (MLP, D)), 'b': jnp.zeros(D)}}
        if kind in ('delta', 'titans'):
            blk['g_beta'] = {'w': jnp.zeros((D, H)), 'b': jnp.zeros(H)}
        if kind == 'titans':
            blk['g_eta'] = {'w': jnp.zeros((D, H)), 'b': jnp.full(H, 2.0)}    # eta≈0.88
            blk['g_alpha'] = {'w': jnp.zeros((D, H)), 'b': jnp.full(H, -4.0)}  # alpha≈0.002
        p['blocks'].append(blk)
    return p

def ln(p, x):
    m = x.mean(-1, keepdims=True); v = x.var(-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + 1e-5) * p['g'] + p['b']

def conv3(p, x):                       # depthwise causal, kernel 3
    xp = jnp.pad(x, ((0, 0), (2, 0), (0, 0)))
    return xp[:, :-2] * p['w'][:, 0] + xp[:, 1:-1] * p['w'][:, 1] + xp[:, 2:] * p['w'][:, 2] + p['b']

def split_heads(x):                    # (B,T,D) -> (B,H,T,DH)
    B, T, _ = x.shape
    return x.reshape(B, T, H, DH).transpose(0, 2, 1, 3)

def l2n(x):
    return x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-6)

def rmsn(x):
    return x / jnp.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)

def rope(x, theta=10000.0):            # x: (B,H,T,DH), DH par
    B, Hh, T, Dh = x.shape
    half = Dh // 2
    freqs = 1.0 / (theta ** (jnp.arange(half) / half))
    ang = jnp.arange(T)[:, None] * freqs[None, :]        # (T, half)
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)

def mixer(blk, x, kind):
    B, T, _ = x.shape
    q = split_heads(x @ blk['q']); k = split_heads(x @ blk['k']); v = split_heads(x @ blk['v'])
    if kind in ('softmax', 'softmax_rope'):
        if kind == 'softmax_rope':
            q, k = rope(q), rope(k)
        att = jnp.einsum('bhtd,bhsd->bhts', q, k) / np.sqrt(DH)
        mask = jnp.tril(jnp.ones((T, T), bool))
        att = jnp.where(mask, att, -1e9)
        y = jnp.einsum('bhts,bhsd->bhtd', jax.nn.softmax(att, -1), v)
        err_n = jnp.zeros((B, H, T))
    else:
        kn = l2n(jax.nn.silu(k)); qn = l2n(jax.nn.silu(q))
        if kind in ('delta', 'titans'):
            beta = jax.nn.sigmoid(x @ blk['g_beta']['w'] + blk['g_beta']['b'])       # (B,T,H)
        else:
            beta = jnp.zeros((B, T, H))
        if kind == 'titans':
            eta = jax.nn.sigmoid(x @ blk['g_eta']['w'] + blk['g_eta']['b'])
            alpha = 0.1 * jax.nn.sigmoid(x @ blk['g_alpha']['w'] + blk['g_alpha']['b'])
        else:
            eta = jnp.zeros((B, T, H)); alpha = jnp.zeros((B, T, H))
        tm = lambda a: a.transpose(2, 0, 1, 3) if a.ndim == 4 else a.transpose(1, 0, 2)
        S0 = jnp.zeros((B, H, DH, DH)); M0 = jnp.zeros((B, H, DH, DH))

        def step(carry, inp):
            S, M = carry
            qt, kt, vt, bt, et, at = inp                     # (B,H,DH) y (B,H)
            y = jnp.einsum('bhij,bhj->bhi', S, qt)           # leer antes de escribir
            pred = jnp.einsum('bhij,bhj->bhi', S, kt)
            err = vt - pred                                  # <-- sorpresa (error de predicción)
            outer = jnp.einsum('bhi,bhj->bhij', err, kt)
            if kind == 'linear':
                S2 = S + jnp.einsum('bhi,bhj->bhij', vt, kt); M2 = M
            elif kind == 'delta':
                S2 = S + bt[..., None, None] * outer; M2 = M
            else:
                M2 = et[..., None, None] * M + bt[..., None, None] * outer
                S2 = (1 - at[..., None, None]) * S + M2
            return (S2, M2), (y, jnp.linalg.norm(err, axis=-1))

        (_, _), (ys, errs) = jax.lax.scan(
            step, (S0, M0),
            (tm(qn), tm(kn), tm(v), tm(beta), tm(eta), tm(alpha)))
        y = rmsn(ys).transpose(1, 2, 0, 3)                   # (B,H,T,DH), norma de lectura
        err_n = errs.transpose(1, 2, 0)                      # (B,H,T)
    y = y.transpose(0, 2, 1, 3).reshape(B, T, D)
    return y @ blk['o'], err_n

def forward(params, x, kind):
    hx = params['emb'][x]
    errs = []
    for blk in params['blocks']:
        mix, e = mixer(blk, conv3(blk['conv'], ln(blk['ln1'], hx)), kind)
        hx = hx + mix
        errs.append(e)
        h2 = ln(blk['ln2'], hx)
        hx = hx + jax.nn.gelu(h2 @ blk['m1']['w'] + blk['m1']['b']) @ blk['m2']['w'] + blk['m2']['b']
    logits = ln(params['ln_f'], hx) @ params['head']['w'] + params['head']['b']
    return logits, jnp.stack(errs)                            # (L,B,H,T)

def loss_fn(params, x, y, kind):
    logits, _ = forward(params, x, kind)
    mask = (y >= 0)
    yl = jnp.where(mask, y, 0)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, yl)
    loss = (ce * mask).sum() / mask.sum()
    acc = ((logits.argmax(-1) == yl) * mask).sum() / mask.sum()
    return loss, acc

# ---------------- train / eval ----------------
def train(kind, steps, seed=0, batch=64, lr=3e-3):
    rng = np.random.default_rng(seed)
    params = init_params(seed, kind)
    sched = optax.warmup_constant_schedule(0.0, lr, 100)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=0.01))
    state = opt.init(params)

    @partial(jax.jit, static_argnames='kind')
    def train_step(params, state, x, y, kind):
        (l, a), g = jax.value_and_grad(loss_fn, has_aux=True)(params, x, y, kind)
        up, state = opt.update(g, state, params)
        return optax.apply_updates(params, up), state, l, a

    t0, hits, hist = time.time(), 0, []
    for s in range(1, steps + 1):
        if s % 2 == 0:
            x, y, _ = gen_overwrite(rng, batch, n=12, r=6)      # T = 50
        else:
            n = int(rng.integers(2, 17))
            x, y = gen_batch(rng, batch, n)                      # T <= 50
        xp = np.full((batch, 50), PAD, np.int32); yp = np.full((batch, 50), -100, np.int32)
        xp[:, :x.shape[1]] = x; yp[:, :y.shape[1]] = y
        params, state, l, a = train_step(params, state, jnp.array(xp), jnp.array(yp), kind)
        if s % 100 == 0 or s == 1:
            l, a = float(l), float(a)
            hist.append({'step': s, 'loss': round(l, 4), 'acc': round(a, 4)})
            print(f'[{kind}] step {s:5d} loss {l:.4f} acc {a:.4f} ({time.time()-t0:.0f}s)', flush=True)
            hits = hits + 1 if a >= 0.995 else 0
            if hits >= 2 and s >= 600:
                print(f'[{kind}] early stop @ {s}'); break
    return params, hist

def evaluate(params, kind, seed=1):
    rng = np.random.default_rng(seed)
    out = {'capacity': {}, 'overwrite': {}, 'surprise': {}}
    fwd = jax.jit(partial(forward, kind=kind))
    for n in [4, 8, 16, 24, 32, 48, 64]:
        accs = []
        for _ in range(4):
            x, y = gen_batch(rng, 64, n)
            logits, _ = fwd(params, jnp.array(x))
            m = y >= 0
            accs.append(((np.array(logits.argmax(-1)) == np.where(m, y, 0)) * m).sum() / m.sum())
        out['capacity'][n] = float(np.mean(accs))
        print(f'[{kind}] carga {n:2d} pares -> acc {out["capacity"][n]:.3f}', flush=True)
    accs = []
    for _ in range(4):
        x, y = gen_stream(rng, 64)
        logits, _ = fwd(params, jnp.array(x))
        m = y >= 0
        accs.append(((np.array(logits.argmax(-1)) == np.where(m, y, 0)) * m).sum() / m.sum())
    out['stream'] = float(np.mean(accs))
    print(f'[{kind}] stream A->B->A: {out["stream"]:.3f}', flush=True)
    au, at = [], []
    for _ in range(4):
        x, y, upd = gen_overwrite(rng, 64)
        logits, _ = fwd(params, jnp.array(x))
        pred = np.array(logits.argmax(-1)); m = y >= 0
        ok = (pred == np.where(m, y, 0))
        qok = ok[:, -16:]
        au.append(qok[upd].mean()); at.append(qok[~upd].mean())
    out['overwrite'] = {'updated': float(np.mean(au)), 'untouched': float(np.mean(at))}
    print(f'[{kind}] sobrescritura: actualizadas {out["overwrite"]["updated"]:.3f} '
          f'| intactas {out["overwrite"]["untouched"]:.3f}', flush=True)
    if kind in ('delta', 'titans', 'linear'):
        x, vpos, groups = gen_surprise(rng, 64)
        _, errs = fwd(params, jnp.array(x))
        e = np.array(errs)[-1].mean(1)[:, vpos]              # última capa, prom. cabezas
        for gi, name in [(0, 'primera'), (1, 'rep_igual'), (2, 'rep_nuevo')]:
            out['surprise'][name] = float(e[:, groups == gi].mean())
        print(f'[{kind}] sorpresa: {out["surprise"]}', flush=True)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--kind', required=True, choices=['softmax', 'softmax_rope', 'linear', 'delta', 'titans'])
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--out', default='/home/claude/telar/results')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    params, hist = train(a.kind, a.steps)
    res = {'kind': a.kind, 'train_history': hist, **evaluate(params, a.kind)}
    n_par = sum(x.size for x in jax.tree_util.tree_leaves(params))
    res['n_params'] = int(n_par)
    with open(f'{a.out}/{a.kind}.json', 'w') as f:
        json.dump(res, f, indent=1)
    print(f'[{a.kind}] listo. params={n_par}', flush=True)
