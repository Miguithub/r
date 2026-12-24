"""Reanudar tras un corte, con los ejecutores del lote detenidos."""
from campana import *
def recover(errors_only=False):
    with LOCK:
        reg=read(REG)
        for e in reg:
            if e['estado'] not in (['error'] if errors_only else ['corriendo','error']):continue
            folder=BASE/e['ruta_carpeta']
            log=folder/'log.txt'
            if (folder/'notebook.ipynb').exists() and (folder/'resultados.csv').exists() and len(read(folder/'resultados.csv'))==12 and (folder/'predicciones.parquet').stat().st_size:
                e['estado']='ok'
                nb=json.loads((folder/'notebook.ipynb').read_text())
                with log.open('a',encoding='utf8') as f:
                    f.write('\nRegistro íntegro restaurado tras interrupción de E/S.\n'+'\n'.join(c['outputs'][0]['text'] for c in nb['cells']))
            elif not errors_only:
                if log.exists(): (folder/'interrupcion.txt').write_bytes(log.read_bytes())
                e['estado']='pendiente'
            print(e['id_experimento'],e['estado'])
        save(REG,reg)
    if not errors_only:
        from etapas import consolidate
        consolidate()
if __name__=='__main__':recover('--solo-errores' in sys.argv)
