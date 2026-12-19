"""Rebuild only Q8 MMQ dispatch, using the existing experimental sparse object."""
import os,pathlib,re,subprocess
w=pathlib.Path(__file__).resolve().parents[2]
b=w.parent/'llama-v100-qwen4'/'build-sm70-sm75'
out=w/'local-bin-tile'; out.mkdir(exist_ok=True)
cs=subprocess.check_output(['ninja','-t','commands','llama-bench'],cwd=b,text=True).splitlines()
c=next(s for s in cs if '/mmq.cu.o ' in s and '/mmq.cu ' in s and '-c ' in s)
link=next(s for s in cs if ' -o bin/libggml-cuda.so.1.3.0 ' in s)
od=re.search(r'(?:^| )(-o )([^ ]+/mmq\.cu\.o)(?: |$)',c)[2]
dst=out/'mmq.cu.o'
s0=b.parent/'ggml/src/ggml-cuda/mmq.cu'
s1=w/'ggml/src/ggml-cuda/mmq.cu'
assert str(s0) in c
c=c.replace(str(s0),str(s1)).replace(od,str(dst))
print(c,flush=True)
subprocess.run(c,cwd=b,shell=True,check=True)
link=link.replace(' -o bin/libggml-cuda.so.1.3.0 ',f' -o {out}/libggml-cuda.so.1.3.0 ').replace(od,str(dst))
link=re.sub(r'[^ ]+/fattn\.cu\.o(?= )',str(w/'local-bin/fattn.cu.o'),link)
subprocess.run(link,cwd=b,shell=True,check=True)
for old in (b/'bin').iterdir():
    if old.name == 'libggml-cuda.so.1.3.0': continue
    tgt=out/old.name
    if tgt.exists() or tgt.is_symlink(): continue
    if old.is_symlink(): tgt.symlink_to(os.readlink(old))
    elif old.is_file(): os.link(old,tgt)
print(out,flush=True)
