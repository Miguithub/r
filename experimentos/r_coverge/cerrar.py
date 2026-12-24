from etapas import *
from final_wf import holdout
from entrega import stage as archive
def finish(s):
    while True:
        with LOCK:
            rows=[e for e in read(REG) if int(e['etapa'])==s]
        if not rows:return False
        if all(e['estado'] in ('ok','error') for e in rows):break
        time.sleep(6)
    if not (BASE/f'resumen_etapa_{s}.md').exists():close(s)
    return True
if __name__=='__main__':
    finish(4)
    finish(5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a=pool.submit(archive,3,97_000_000)
        holdout()
        a.result()
