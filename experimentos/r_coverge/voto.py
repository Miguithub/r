"""Selección de KNN por log-loss y, en empate, Brier, solo en validación.

El mismo banco cronológico da vecinos a los seis objetivos. k cuenta los
primeros k vecinos geométricos. Los retornos planos no aportan masa binaria
y se excluyen al medir esa tarea. En tres clases sí cuentan como neutrales.

Se normalizan los pesos al máximo de cada consulta y se añade media
observación por clase (suavizado simétrico). Una fila sin votos válidos da
la distribución uniforme. En la inversa, si hay coincidencias exactas,
solo ellas reciben peso. Para los kernels, bandwidth = bw * distancia_k.
Si distancia_k = 0 los k vecinos coinciden y reciben pesos iguales.
"""
import numpy as np


H = (10, 15, 30)
KS = (1, 3, 5, 10, 20, 50, 100, 200)
WEIGHTS = (
    ("uniforme", 0.0), ("inversa", 0.0),
    ("gaussiana", 0.5), ("gaussiana", 1.0),
    ("epanechnikov", 1.1), ("epanechnikov", 2.0),
)
ALPHA = 0.5


def _labels(y):
    """Cuatro bloques de cuatro flotantes por fila para productos SIMD."""
    a = np.empty((len(y), 16), dtype=np.float32)
    a[:, 0:15:5] = y < 0
    a[:, 1:15:5] = y > 0
    a[:, 2:15:5] = y < -0.002
    a[:, 3:15:5] = np.abs(y) <= 0.002
    a[:, 4:15:5] = y > 0.002
    a[:, 15] = 0
    return a


def _weights(d, choices):
    """Salida por consulta, esquema y vecino, con d ya truncado a k."""
    w = np.empty((len(d), len(choices), d.shape[1]), dtype=np.float32)
    norm2 = None
    for j, (method, bw) in enumerate(choices):
        out = w[:, j, :]
        if method == "uniforme":
            out.fill(1)
        elif method == "inversa":
            out.fill(1)
            np.divide(d[:, :1], d, out=out, where=d > 0)
        else:
            if norm2 is None:
                norm2 = d / np.where(d[:, -1:] > 0, d[:, -1:], 1)
                np.square(norm2, out=norm2)
            if method == "gaussiana":
                np.multiply(norm2, -0.5 / bw**2, out=out)
                np.exp(out, out=out)
            elif method == "epanechnikov":
                np.multiply(norm2, -1 / bw**2, out=out)
                out += 1
                np.maximum(out, 0, out=out)
            else:
                raise ValueError(method)
            out *= 1 / out[:, :1].copy()
    return w


def _prob(sums, col, nc):
    a = sums[..., col:col+nc].astype(np.float64)
    a += ALPHA
    return a / a.sum(axis=-1, keepdims=True)


def _score(p, obs):
    # Las filas sin etiqueta binaria contribuyen 0 al numerador y denominador.
    n = obs.sum(dtype=np.float64)
    if not n:
        raise ValueError("Validación sin etiquetas para un objetivo")
    true_p = np.einsum("nwc,nc->nw", p, obs)
    valid = obs.sum(axis=1)[:, None]
    brier = np.einsum("nwc,nwc->nw", p, p)
    brier = ((1 + brier) * valid - 2 * true_p).sum(axis=0) / n
    loss = -np.log(true_p + (1 - valid)).sum(axis=0) / n
    return loss, brier


def grid(d, idx, y, fit, params=None):
    """Devuelve parámetros, probabilidades y tabla larga de la grilla.

    d e idx tienen forma (consultas, 200). y y fit son log-retornos en el
    orden 10, 15 y 30 min para entrenamiento y validación respectivamente.
    Si se pasa params, no se lee fit ni se realiza selección.
    """
    tune = params is None
    if tune and fit is None:
        raise ValueError("Falta validación para seleccionar hiperparámetros")
    y = np.asarray(y)
    d = np.asarray(d, dtype=np.float32)
    idx = np.asarray(idx)
    if d.shape != idx.shape or d.ndim != 2 or y.shape != (len(y), 3):
        raise ValueError("Dimensiones incompatibles para vecinos y objetivos")
    if not np.isfinite(y).all() or idx.min() < 0 or idx.max() >= len(y):
        raise ValueError("Banco con etiquetas ausentes o índices inválidos")
    if not np.isfinite(d).all() or d.min() < 0:
        raise ValueError("Distancia negativa o no finita")
    if tune:
        params = {}
        fit = np.asarray(fit)
        if fit.shape != (len(d), 3) or not np.isfinite(fit).all():
            raise ValueError("Etiquetas de validación incompatibles")
        truth = _labels(fit)
        ks = KS
    else:
        ks = sorted({a["k"] for a in params.values()})
    if d.shape[1] < max(ks):
        raise ValueError("Faltan vecinos para la grilla solicitada")
    pred, rows = {}, []
    labels = _labels(y)[idx[:, :max(ks)]]
    for k in ks:
        choices = WEIGHTS if tune else tuple(dict.fromkeys(
            (a["ponderacion"], a["bw"]) for a in params.values() if a["k"] == k
        ))
        w = _weights(d[:, :k], choices)
        sums = w @ labels[:, :k]
        del w
        for j, h in enumerate(H):
            for nc, col in ((2, 5*j), (3, 5*j+2)):
                key = f"{h}_{nc}"
                if not tune:
                    a = params[key]
                    if a["k"] == k:
                        ix = choices.index((a["ponderacion"], a["bw"]))
                        pred[key] = _prob(sums[:, ix], col, nc)
                    continue
                p = _prob(sums, col, nc)
                loss, brier = _score(p, truth[:, col:col+nc])
                for ix, (method, bw) in enumerate(choices):
                    result = dict(k=k, ponderacion=method, bw=bw,
                                  log_loss=float(loss[ix]), brier=float(brier[ix]))
                    rows.append(dict(h=h, clases=nc, **result))
                    old = params.get(key)
                    if old is None or (loss[ix], brier[ix]) < (old["log_loss"], old["brier"]):
                        params[key] = result
                        pred[key] = p[:, ix].copy()
    return params, pred, rows
