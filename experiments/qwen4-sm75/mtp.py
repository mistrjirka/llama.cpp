#!/usr/bin/env python3
"""Compare verified Qwen4 MTP proposals on a fixed cached 100k prefix."""
import argparse, json, os, pathlib, socket, subprocess, time, urllib.request
ap=argparse.ArgumentParser()
ap.add_argument("modes",nargs="+",choices=["off","narrow"])
ap.add_argument("--split",default="60,40")
ap.add_argument("--caps",default="0,1,3,3,1,0")
ap.add_argument("--max",type=int,default=3)
ap.add_argument("--defer-prompt",action="store_true")
ap.add_argument("--tag",default="")
a=ap.parse_args()
root=pathlib.Path(__file__).resolve().parents[2]
bin_dir=pathlib.Path(os.environ.get("QWEN_TEST_BIN_DIR",str(root/"local-bin")))
results=root.parent/"qwen4-v100-100k-20261219"
mdir=pathlib.Path.home()/"models/Qwen4-35B-A3B"
weights=mdir/"Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
draft=mdir/"mtp-Qwen4-35B-A3B-Q8_0.gguf"
base=json.loads((results/"retrieval-100000-60-40-tokens.json").read_text())[:100000]
assert len(base)==100000
def req(port,path,obj=None,timeout=420):
    st=time.monotonic()
    r=urllib.request.Request(f"http://127.0.0.1:{port}{path}",None if obj is None else json.dumps(obj).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=timeout) as f:
        if obj and obj.get("stream"):
            data=[]; first=None
            for line in f:
                if not line.startswith(b"data: "): continue
                try: o=json.loads(line[6:])
                except ValueError: continue
                if first is None and (o.get("content") or o.get("tokens")): first=time.monotonic()-st
                data.append(o)
            final=data[-1]; final["ttft_wall_ms"]=None if first is None else first*1000
            final["stream_text"]="".join(o.get("content","") for o in data)
            final["stream_tokens"]=[t for o in data for t in (o.get("tokens") or [])]
            return final
        return json.load(f)
def gate():
    consecutive=0
    for _ in range(20):
        rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        data=[list(map(int,r.split(","))) for r in rows.splitlines()]
        ok=len(data)==2 and all(u<=25 and m<=(1024 if idx==0 else 3584) for idx,m,u in data)
        consecutive=consecutive+1 if ok else 0
        if consecutive>=2: return
        time.sleep(2)
    raise RuntimeError("GPUs busy; did not start an MTP server")
for mode in a.modes:
    gate()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    out=results/f"mtp-100k-{a.split.replace(',','-')}-{mode}{a.tag}"
    env=dict(os.environ,LD_LIBRARY_PATH=str(bin_dir),GGML_CUDA_QWEN4_SM75_SPARSE=mode,
             CUDA_VISIBLE_DEVICES="GPU-1d64d3a4-4aea-87ec-9048-33a5217efd79,GPU-30acbf2b-a41a-8b88-e298-fe66c4138b29")
    cmd=[str(bin_dir/"llama-server"),"-m",str(weights),"--host","127.0.0.1","--port",str(port),
         "-ngl","all","-sm","layer","-ts",a.split,"-fit","off","-fa","on","-c","103424","-lzm","off",
         "-np","1","-t","12","-b","1024","-ub","512","--no-warmup","--no-mmproj","-cram","0",
         "--spec-type","draft-mtp","--spec-draft-model",str(draft),"--spec-draft-n-max",str(a.max),
         "--spec-draft-device","CUDA1","--spec-draft-ngl","all"]
    if a.defer_prompt: cmd.append("--spec-mtp-defer-prompt")
    with out.with_suffix(".log").open("wb") as fd:
        proc=subprocess.Popen(cmd,stdout=fd,stderr=fd,env=env)
        try:
            for i in range(180):
                if proc.poll() is not None: raise RuntimeError(f"MTP server exited {proc.returncode}: {out}.log")
                try:
                    if req(port,"/health",timeout=1).get("status")=="ok": break
                except OSError: pass
                time.sleep(1)
            else: raise RuntimeError("MTP server failed health check")
            def tok(s): return req(port,"/tokenize",{"content":s,"add_special":False})["tokens"]
            head=tok("\n--- coding task ---\n")
            tail=tok("\nWrite Python code for a simple in-memory LRU cache with get and put. Output code only.\nPython code:\n")
            suffix=head+base[400:400+1024-len(head)-len(tail)]+tail
            assert len(suffix)==1024
            def complete(prompt,cap,n=160,stream=True):
                return req(port,"/completion",{"prompt":prompt,"n_predict":n,"temperature":0.0,"seed":78,
                    "cache_prompt":True,"return_tokens":True,"speculative_n_max":cap,"stream":stream})
            warm=complete(base,0,1,False)
            out.with_name(out.name+"-prefix.json").write_text(json.dumps(warm,indent=2))
            print(mode,"prefix",warm.get("timings"),flush=True)
            data=[]
            for i,cap in enumerate(map(int,a.caps.split(","))):
                # Reset to the identical prefix before each warm sample, not the previous full suffix.
                reset=complete(base,0,1,False) if i else None
                res=complete(base+suffix,cap)
                data.append({"cap":cap,"repetition":i,"reset_timings":None if reset is None else reset.get("timings"),"result":res})
                out.with_suffix(".json").write_text(json.dumps(data,indent=2))
                print(mode,cap,i,res.get("ttft_wall_ms"),res.get("timings"),flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
