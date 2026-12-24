from pathlib import Path
import zipfile,sys,hashlib
from datos import BASE
OUT=BASE/'entrega'
OUT.mkdir(exist_ok=True)
def package(files,name):
    path=OUT/(name+'.zip')
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files:
            if f.is_file():z.write(f,f.relative_to(BASE),compress_type=zipfile.ZIP_STORED if f.suffix in ['.parquet','.xlsx'] else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as z: assert z.testzip() is None
    print(path.name,path.stat().st_size,hashlib.file_digest(open(path,'rb'),'md5').hexdigest(),flush=True)
def stage(s,maxsize):
    name=['controles','etapa_1_individuales','etapa_2_dobles','etapa_3_triples_y_mas'][s]
    items=sorted((BASE/name).glob('EXP_*'))
    chunk=[];size=0
    def end():
        suffix='_'+chunk[0].name[4:8]+'-'+chunk[-1].name[4:8] if len(chunk)<len(items) else ''
        package([f for d in chunk for f in sorted(d.glob('*'))],name+suffix)
    for d in items:
        length=sum(f.stat().st_size for f in d.glob('*'))
        if chunk and size+length>maxsize:end();chunk=[];size=0
        chunk.append(d);size+=length
    if chunk:end()
if __name__=='__main__':
    if sys.argv[1]=='raiz':
        package([p for p in BASE.iterdir() if p.is_file() and p.suffix in {'.py','.md','.json','.csv','.ipynb','.txt','.mjs','.xlsx','.gz'}],'00_codigo_e_informes')
    else:stage(int(sys.argv[1]),int(sys.argv[2])*1000000)
