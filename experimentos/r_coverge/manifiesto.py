from entrega import *
from campana import read,save,REG
if __name__=='__main__':
    ids=[];entries=[]
    for p in sorted(OUT.glob('*.zip')):
        if p.name=='00_codigo_e_informes.zip':continue
        with zipfile.ZipFile(p) as z:
            names=z.namelist()
            notebooks=sorted([name.split('/')[1][:8] for name in names if name.endswith('/notebook.ipynb')])
        ids.extend(notebooks)
        with p.open('rb') as f:md5=hashlib.file_digest(f,'md5').hexdigest()
        with p.open('rb') as f:sha256=hashlib.file_digest(f,'sha256').hexdigest()
        entries.append(dict(archivo=p.name,desde=notebooks[0] if notebooks else '',hasta=notebooks[-1] if notebooks else '',notebooks=len(notebooks),archivos=len(names),bytes=p.stat().st_size,md5=md5,sha256=sha256))
    assert sorted(ids)==sorted(e['id_experimento'] for e in read(REG))
    save(BASE/'MANIFIESTO.csv',entries)
    print(len(entries),len(ids),sum(k['archivos'] for k in entries))
