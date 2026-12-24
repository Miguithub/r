"""KS por tercil para ventanas de 1, 10 y 30 minutos al cierre de cada bloque.

Cada grupo contiene (D+, D-) por tercil inferior, central y superior.
D+ = sup max(F_ventana - F_ref, 0), D- = sup max(F_ref - F_ventana, 0).
Con empates en los cuantiles, los átomos de ambos cortes son del tercil central.
Los grupos son normal, histórica de 7 días y diaria de 24 horas, en ese orden.
Los dos últimos usan bloques completos anteriores, sin el bloque actual.
Si no alcanzan, el grupo queda en NaN. No se ajusta nada sobre el futuro.

Normal: KS continuo exacto sobre z de la propia ventana (desvío poblacional,
z = 0 para una ventana constante). Para las referencias empíricas se calcula
KS exacto tras discretizar ambas muestras en la misma malla fija no lineal,
con cero aislado y 1.536 celdas por signo. El código de magnitud de cada
retorno no nulo es min(1536, ceil(112 * asinh(1e7 * abs(r)))). Esto preserva
el signo y evita ordenar de nuevo hasta 604.800 segundos por cada consulta.
"""

import numpy as np
from scipy.special import ndtr


_M = 1536
_BINS = 2 * _M + 1
_CHUNK = 384
_H = 336
_D = 48
_BLOCK = 1800


def _extrema(delta, q1, q2):
    # La última columna es un centinela que asegura un tercer segmento.
    n, stride = delta.shape
    offsets = np.arange(n) * stride
    starts = np.column_stack((offsets, offsets + q1, offsets + q2))
    lo = np.minimum.reduceat(delta.ravel(), starts.ravel()).reshape(n, 3)
    hi = np.maximum.reduceat(delta.ravel(), starts.ravel()).reshape(n, 3)
    # reduceat toma un elemento incluso si dos cortes coinciden.
    lo[q1 == 0, 0] = hi[q1 == 0, 0] = 0
    lo[q1 == q2, 1] = hi[q1 == q2, 1] = 0
    return lo, hi


def _pair(plus, minus):
    return np.maximum(np.stack((plus, minus), axis=2), 0).reshape(len(plus), 6)


def _normal(x):
    n, w = x.shape
    z = x - x.mean(axis=1, keepdims=True, dtype=np.float64)
    sd = np.sqrt(np.mean(z * z, axis=1, keepdims=True))
    z /= np.where(sd > 0, sd, 1)
    z[x.max(axis=1) == x.min(axis=1)] = 0
    z.sort(axis=1)
    u = ndtr(z, out=z)
    a = np.count_nonzero(u < 1 / 3, axis=1)
    b = np.count_nonzero(u <= 2 / 3, axis=1)
    d = np.zeros((n, w + 1))
    d[:, :-1] = np.arange(1, w + 1) / w - u
    d[:, -1] = d[:, -2]
    lo, hi = _extrema(d, a, b)
    # Para el supremo negativo se necesita el límite izquierdo de cada salto.
    lo -= 1 / w
    lo[a == 0, 0] = lo[a == b, 1] = lo[b == w, 2] = 0
    hi[b == w, 2] = 0
    # En los extremos de cada tercil también puede darse el supremo.
    cuts = np.column_stack((np.zeros(n), a / w - 1 / 3, b / w - 2 / 3, np.zeros(n)))
    hi = np.maximum(hi, np.maximum(cuts[:, :-1], cuts[:, 1:]))
    lo = np.minimum(lo, np.minimum(cuts[:, :-1], cuts[:, 1:]))
    return _pair(hi, -lo)


def _hist(code):
    offset = np.arange(len(code), dtype=np.int32)[:, None] * _BINS
    count = np.bincount((code + offset).ravel(), minlength=len(code) * _BINS)
    return count.reshape(-1, _BINS).cumsum(axis=1, dtype=np.int32)


def _reference(total, blocks):
    ref = total[_H:-1] - total[_H - blocks:-1 - blocks]
    size = blocks * _BLOCK
    a = (ref >= size // 3).argmax(axis=1)
    b = (ref >= 2 * size // 3).argmax(axis=1) + 1
    return ref, size, a, b


def _empirical(hist, w, ref, size, a, b):
    # Diferencia de conteos en enteros, escalada al tamaño de la referencia.
    d = np.zeros((len(hist), _BINS + 1), dtype=np.int32)
    np.multiply(hist, size // w, out=d[:, :-1])
    d[:, :-1] -= ref
    lo, hi = _extrema(d, a, b)
    # Justo después del segundo corte la FDA sigue constante hasta el salto
    # siguiente. El límite por la derecha pertenece también al tercil alto.
    right = d[np.arange(len(hist)), b - 1]
    lo[:, 2] = np.minimum(lo[:, 2], right)
    hi[:, 2] = np.maximum(hi[:, 2], right)
    return _pair(hi, -lo) / size


def build(r):
    """Recibe log-retornos cronológicos contiguos de forma (n, 1800)."""
    if r.ndim != 2 or r.shape[1] != _BLOCK:
        raise ValueError("Se necesitan bloques contiguos de 1800 segundos")
    out = {f"ks{m}": np.full((len(r), 18), np.nan, np.float32) for m in (1, 10, 30)}
    past = np.zeros((_H, _BINS), dtype=np.int32)
    for i in range(0, len(r), _CHUNK):
        x = np.asarray(r[i:i + _CHUNK], dtype=np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"Retorno no finito en el lote que comienza en {i}")
        mag = np.ceil(112 * np.arcsinh(1e7 * np.abs(x)))
        code = (_M + np.sign(x) * np.minimum(_M, mag)).astype(np.int32)
        full = _hist(code)
        buf = np.vstack((past, full))
        past = buf[-_H:].copy()
        total = np.zeros((len(buf) + 1, _BINS), dtype=np.int32)
        np.cumsum(buf, axis=0, out=total[1:])
        refs = [_reference(total, blocks) for blocks in (_H, _D)]
        for m in (1, 10, 30):
            w = m * 60
            dst = out[f"ks{m}"][i:i + len(x)]
            dst[:, :6] = _normal(x[:, -w:])
            hist = full if m == 30 else _hist(code[:, -w:])
            for j, (blocks, ref) in enumerate(zip((_H, _D), refs), start=1):
                first = max(0, blocks - i)
                if first < len(x):
                    values = _empirical(hist, w, *ref)
                    dst[first:, 6 * j:6 * j + 6] = values[first:]
    return out
