"""Validación independiente de KS con los primeros 2.000 bloques de la fuente."""
import numpy as np
from scipy.special import ndtr

import datos
import ks


def _code(x):
    return np.sign(x) * np.minimum(1536, np.ceil(112 * np.arcsinh(np.abs(x) * 1e7)))


def _oracle(r, i, m):
    x = r[i, -m * 60:]
    u = np.sort(ndtr((x - x.mean()) / x.std()))
    expected = []
    for low, high in zip([0, 1 / 3, 2 / 3], [1 / 3, 2 / 3, 1]):
        v = np.unique(np.r_[low, u[(u >= low) & (u <= high)], high])
        plus = np.searchsorted(u, v, 'right') / len(u) - v
        minus = v - np.searchsorted(u, v, 'left') / len(u)
        expected.extend([max(0, plus.max()), max(0, minus.max())])
    for w in [336, 48]:
        c = _code(x)
        g = _code(r[i - w:i].ravel())
        support = np.unique(np.r_[g, c, -1537, 1537])
        a, b = np.quantile(g, [1/3, 2/3], method='inverted_cdf')
        delta = (np.searchsorted(np.sort(c), support, side='right') / len(c)
                 - np.searchsorted(np.sort(g), support, side='right') / len(g))
        for mask in [support < a, (support >= a) & (support <= b), support >= b]:
            expected.extend([max(0, delta[mask].max()), max(0, -delta[mask].min())])
    return expected


def test_ks():
    datos.check()
    r = np.load(datos.CACHE / "r.npy", mmap_mode="r")[:2000]
    a = ks.build(r)
    b = ks.build(r[:800])
    for k in a:
        np.testing.assert_array_equal(a[k][:800], b[k])
        assert np.isfinite(a[k][336:]).all()
        assert np.isnan(a[k][:336, 6:12]).all()
        assert np.isnan(a[k][:48, 12:]).all()
        assert 0 <= np.nanmin(a[k]) <= np.nanmax(a[k]) <= 1
    for i in [336, 383, 384, 990, 1999]:
        for m in [1, 10, 30]:
            expected = _oracle(r.astype(float), i, m)
            np.testing.assert_allclose(a[f"ks{m}"][i], expected, atol=1e-7, rtol=0)


if __name__ == "__main__":
    test_ks()
    print("KS verificado en 15 ventanas y prefijo de 800 anclas.")
