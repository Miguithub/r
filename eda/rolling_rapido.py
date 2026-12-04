# === Rolling robusto exacto en O(log n) por fila (reemplazo de EDA.rolling) ===
# Mismo resultado que la consulta DuckDB original:
#   ventana = n filas anteriores dentro del segmento (ROWS BETWEEN n PRECEDING AND 1 PRECEDING),
#   media, sd muestral, mediana, MAD (mediana de |x - mediana|, ambas interpoladas como quantile_cont),
#   q04/q96 con quantile_cont, z solo con ventana completa (cantidad == n).
# Se mantiene un arreglo ordenado de la ventana; la MAD sale como k-ésimo de dos secuencias ordenadas.
# Mismo nombre de método ('rolling') => mismas claves de checkpoint: lo ya confirmado se reutiliza.
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, gc, time
try:
    from numba import njit
except ImportError:  # solo para pruebas fuera de Colab
    def njit(*a, **k):
        return a[0] if a and callable(a[0]) else (lambda f: f)

@njit
def _qcont(s, k, q):
    h = (k - 1) * q
    lo = int(np.floor(h))
    if lo + 1 < k:
        return s[lo] + (h - lo) * (s[lo + 1] - s[lo])
    return s[lo]

@njit
def _kth_dist(s, p, k, m, r):
    # r-ésimo (base 0) menor valor de |s_j - m|, s[0:k] ordenado, p = primer índice con s[p] >= m.
    # A_t = m - s[p-1-t] (t < p) y B_t = s[p+t] - m (t < k-p) son crecientes.
    na = p; nb = k - p
    lo = r + 1 - nb
    if lo < 0: lo = 0
    hi = r + 1
    if hi > na: hi = na
    while lo < hi:
        i = (lo + hi) // 2
        j = r + 1 - i
        if m - s[p - 1 - i] < s[p + j - 1] - m: lo = i + 1
        else: hi = i
    i = lo; j = r + 1 - i
    best = -np.inf
    if i > 0:
        v = m - s[p - i]
        if v > best: best = v
    if j > 0:
        v = s[p + j - 1] - m
        if v > best: best = v
    return best

@njit
def _search(s, k, v):
    lo = 0; hi = k
    while lo < hi:
        mid = (lo + hi) // 2
        if s[mid] < v: lo = mid + 1
        else: hi = mid
    return lo

@njit
def _rolling_kernel(x, seg, n, center, s, ring, st, fs,
                    cnt, media, sd, med, mad, q04, q96):
    # st = [k_validos, filas_en_ventana, cabeza, desde_recalculo, ultimo_segmento, inicializado]
    # fs = [suma(y), suma(y^2)] con y = x - center
    k = st[0]; filled = st[1]; head = st[2]; since = st[3]; last = st[4]; init = st[5]
    S = fs[0]; SS = fs[1]
    nan = np.nan
    for i in range(x.shape[0]):
        if init == 0 or seg[i] != last:
            k = 0; filled = 0; head = 0; since = 0; S = 0.0; SS = 0.0
            last = seg[i]; init = 1
        # --- estadísticos de la ventana previa (sin la fila actual)
        cnt[i] = k
        if k > 0:
            media[i] = center + S / k
            if k > 1:
                if s[0] == s[k - 1]:  # ventana constante: sd exactamente 0 (como DuckDB)
                    sd[i] = 0.0
                else:
                    var = (SS - S * S / k) / (k - 1)
                    sd[i] = np.sqrt(var) if var > 0 else 0.0
            else:
                sd[i] = nan
            m = _qcont(s, k, 0.5)
            med[i] = m
            q04[i] = _qcont(s, k, 0.04)
            q96[i] = _qcont(s, k, 0.96)
            p = _search(s, k, m)
            h = (k - 1) * 0.5
            r = int(np.floor(h))
            d0 = _kth_dist(s, p, k, m, r)
            if r + 1 < k:
                d1 = _kth_dist(s, p, k, m, r + 1)
                mad[i] = d0 + (h - r) * (d1 - d0)
            else:
                mad[i] = d0
        else:
            media[i] = nan; sd[i] = nan; med[i] = nan; mad[i] = nan; q04[i] = nan; q96[i] = nan
        # --- incorporar x[i] y retirar la fila que sale
        new = x[i]; newok = np.isfinite(new)
        if filled < n:
            ring[(head + filled) % n] = new; filled += 1
            old = nan; oldok = False
        else:
            old = ring[head]; oldok = np.isfinite(old)
            ring[head] = new; head = (head + 1) % n
        if oldok and newok:
            po = _search(s, k, old); pn = _search(s, k, new)
            if pn <= po:
                for t in range(po, pn, -1): s[t] = s[t - 1]
                s[pn] = new
            else:
                for t in range(po, pn - 1): s[t] = s[t + 1]
                s[pn - 1] = new
            y0 = old - center; y1 = new - center
            S += y1 - y0; SS += y1 * y1 - y0 * y0
        elif oldok:
            po = _search(s, k, old)
            for t in range(po, k - 1): s[t] = s[t + 1]
            k -= 1
            y0 = old - center; S -= y0; SS -= y0 * y0
        elif newok:
            pn = _search(s, k, new)
            for t in range(k, pn, -1): s[t] = s[t - 1]
            s[pn] = new; k += 1
            y1 = new - center; S += y1; SS += y1 * y1
        since += 1
        if since >= n:  # recálculo exacto periódico: evita deriva numérica de las sumas
            S = 0.0; SS = 0.0
            for t in range(k):
                y = s[t] - center; S += y; SS += y * y
            since = 0
    st[0] = k; st[1] = filled; st[2] = head; st[3] = since; st[4] = last; st[5] = init
    fs[0] = S; fs[1] = SS

class RollingRobusto:
    """Estado persistente entre bloques; procesa la serie en orden de indice."""
    def __init__(self, n, center):
        self.n = int(n); self.center = float(center)
        self.s = np.empty(self.n, np.float64); self.ring = np.empty(self.n, np.float64)
        self.st = np.zeros(6, np.int64); self.fs = np.zeros(2, np.float64)
        self.codes = {}
    def _seg(self, seg):
        try:
            return np.ascontiguousarray(np.asarray(seg).astype(np.int64))
        except (TypeError, ValueError):
            return np.array([self.codes.setdefault(v, len(self.codes)) for v in seg], np.int64)
    def step(self, x, seg):
        x = np.ascontiguousarray(np.asarray(x, np.float64)); L = len(x)
        cnt = np.empty(L, np.int64)
        out = [np.empty(L, np.float64) for _ in range(6)]
        _rolling_kernel(x, self._seg(seg), self.n, self.center, self.s, self.ring, self.st, self.fs, cnt, *out)
        return cnt, out

def _tabla(b, n, cnt, out):
    media, sd, med, mad, q04, q96 = out
    x = b.column(3).to_numpy(zero_copy_only=False).astype(np.float64)
    full = cnt == n
    with np.errstate(divide='ignore', invalid='ignore'):
        zc = np.where(full & (sd != 0), (x - media) / sd, np.nan)
        zm = np.where(full & (mad != 0), (x - med) / (1.4826 * mad), np.nan)
        ric = (q96 - q04) / 3.5014
        zr = np.where(full & (ric != 0), (x - med) / ric, np.nan)
    col = lambda a: pa.array(a, mask=~np.isfinite(a))
    return pa.table({'indice': b.column(0), 'segmento': b.column(1), 'tiempo': b.column(2), 'x': b.column(3),
                     'media': col(media), 'sd': col(sd), 'mediana': col(med), 'mad': col(mad),
                     'q04': col(q04), 'q96': col(q96), 'z_clasico': col(zc), 'z_MAD': col(zm),
                     'z_RIC92': col(zr), 'ventana_completa': pa.array(full)})

def _q(s): return "'" + str(s).replace("'", "''") + "'"

def rolling(self, name, n, scope='calibracion'):
    folder = self.registry[name]['folder']; path = self.cache/f'{name}_P4_{scope}_n{n}.parquet'
    first = self.sql(f'SELECT x FROM {self.view(name)} WHERE isfinite(x) ORDER BY indice LIMIT 1').fetchall()
    center = first[0][0] if first else 0.
    self.disk(self.N*128)
    calc = RollingRobusto(n, center); writer = None; t0 = time.time(); done = 0
    reader = self.sql(f'SELECT indice,segmento,tiempo,x FROM {self.view(name)} ORDER BY indice').fetch_record_batch(1 << 20)
    try:
        for b in reader:
            cnt, out = calc.step(b.column(3).to_numpy(zero_copy_only=False), b.column(1).to_numpy(zero_copy_only=False))
            tab = _tabla(b, n, cnt, out)
            if writer is None: writer = pq.ParquetWriter(str(self.parquet_partial(path)), tab.schema, compression='zstd')
            writer.write_table(tab, row_group_size=65536)
            done += len(cnt); del tab, out, cnt
            if done % (16 << 20) < (1 << 20):
                print(f'  rolling {name} n={n}: {done/self.N:.1%} ({(time.time()-t0)/60:.1f} min)', flush=True)
    finally:
        if writer: writer.close()
    self.finish_parquet(path)
    self._artifact(path)
    row = self.sql(f'''SELECT var_samp(sd) varianza_sd,var_samp(media) varianza_media,
    var_samp(mediana) varianza_mediana,count(*) FILTER(WHERE ventana_completa AND mad=0) ventanas_MAD_cero,
    count(*) FILTER(WHERE ventana_completa AND q96=q04) ventanas_RIC_cero
    FROM read_parquet({_q(path)}) WHERE ventana_completa''').to_arrow_table().to_pylist()
    self.table(row, folder, f'{name}_P1_rolling_{scope}_n{n}')
    for c in ['z_clasico', 'z_MAD', 'z_RIC92']:
        self.series(f'{name}_{c}_{scope}_n{n}', c, folder, f'read_parquet({_q(path)})', feature=(scope == 'calibracion'))
    print(f'  rolling {name} n={n} terminado en {(time.time()-t0)/60:.1f} min', flush=True)
    return path

def validar(eda, name='r1', n=300, scope='historico', filas=2_000_000, tol=1e-9, tol_momentos=1e-6):
    """Compara contra el Parquet que DuckDB ya generó para un n chico."""
    ref_path = eda.cache/f'{name}_P4_{scope}_n{n}.parquet'
    first = eda.sql(f'SELECT x FROM {eda.view(name)} WHERE isfinite(x) ORDER BY indice LIMIT 1').fetchall()
    calc = RollingRobusto(n, first[0][0] if first else 0.)
    src = eda.sql(f'SELECT indice,segmento,tiempo,x FROM {eda.view(name)} WHERE indice<{filas} ORDER BY indice').to_arrow_table()
    b = src.combine_chunks().to_batches()[0]
    cnt, out = calc.step(b.column(3).to_numpy(zero_copy_only=False), b.column(1).to_numpy(zero_copy_only=False))
    new = _tabla(b, n, cnt, out)
    ref = eda.sql(f'SELECT * FROM read_parquet({_q(ref_path)}) WHERE indice<{filas} ORDER BY indice').to_arrow_table()
    peor = 0.
    for c in ['media', 'sd', 'mediana', 'mad', 'q04', 'q96', 'z_clasico', 'z_MAD', 'z_RIC92']:
        a = new[c].to_numpy(zero_copy_only=False).astype(float); r = ref[c].to_numpy(zero_copy_only=False).astype(float)
        nulos = int((np.isnan(a) != np.isnan(r)).sum()); ok = ~np.isnan(a) & ~np.isnan(r)
        rel = float(np.max(np.abs(a[ok]-r[ok]) / np.maximum(np.abs(r[ok]), 1e-12))) if ok.any() else 0.
        print(f'{c:10s} nulos distintos={nulos:6d}  error relativo máx={rel:.2e}')
        lim = tol_momentos if c in ('media', 'sd', 'z_clasico') else tol
        peor = max(peor, rel / lim * tol if nulos == 0 else np.inf)
    vc = int((new['ventana_completa'].to_numpy(zero_copy_only=False) != ref['ventana_completa'].to_numpy(zero_copy_only=False)).sum())
    print('ventana_completa distintas:', vc)
    if vc or peor > tol: raise AssertionError('No coincide con DuckDB: no aplicar el reemplazo.')
    print('OK: idéntico a DuckDB en', len(cnt), 'filas')

