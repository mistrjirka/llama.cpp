#!/usr/bin/env python3
"""Compare GPU-resident ordinary MoE versus request-wide layer-first on the same tokens."""
import argparse, json, os, pathlib, socket, subprocess, time, urllib.request
ap=argparse.ArgumentParser()
ap.add_argument("modes",nargs="+",choices=["ordinary","layer-first","layer-first-host"])
ap.add_argument("--sizes",default="256,1024,4096,8192")
ap.add_argument("--suffix-repeats",type=int,default=2)
ap.add_argument("--batch",type=int,default=1024)
ap.add_argument("--tag",default="")
a=ap.parse_args()
root=pathlib.Path(__file__).resolve().parents[2]
bin_dir=root/"local-bin"
results=root.parent/"qwen4-v100-100k-20261219"
mdir=pathlib.Path.home()/"models/Qwen4-35B-A3B"
weights=mdir/"Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
base=json.loads((results/"retrieval-100000-60-40-tokens.json").read_text())
sizes=list(map(int,a.sizes.split(",")))
assert len(base)>=max(sizes)
def req(port,path,obj=None,timeout=140):
    r=urllib.request.Request(f"http://127.0.0.1:{port}{path}",None if obj is None else json.dumps(obj).encode(),{"Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=timeout) as f: return json.load(f)
def gate():
    consecutive=0
    for _ in range(20):
        rows=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True)
        data=[list(map(int,r.split(","))) for r in rows.splitlines()]
        ok=len(data)==2 and all(u<=25 and m<=(1024 if idx==0 else 3584) for idx,m,u in data)
        consecutive=consecutive+1 if ok else 0
        if consecutive>=2: return
        time.sleep(2)
    raise RuntimeError("GPUs busy; did not start a server")
for mode in a.modes:
    gate()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
    out=results/f"moe-layer-first-{mode}{a.tag}"
    env=dict(os.environ,LD_LIBRARY_PATH=str(bin_dir),GGML_CUDA_QWEN4_SM75_SPARSE="narrow",
             CUDA_VISIBLE_DEVICES="GPU-1d64d3a4-4aea-87ec-9048-33a5217efd79,GPU-30acbf2b-a41a-8b88-e298-fe66c4138b29")
    cmd=[str(bin_dir/"llama-server"),"-m",str(weights),"--host","127.0.0.1","--port",str(port),
         "-ngl","all","-sm","layer","-ts","60,40","-fit","off","-fa","on","-c","12288","-lzm","off",
         "-np","1","-t","12","-b",str(a.batch),"-ub","512","--no-warmup","--no-mmproj","-cram","0"]
    if mode!="ordinary":
        cmd.append("--moe-layer-first")
    if mode=="layer-first":
        env.update({f"LLAMA_MOE_LAYER_FIRST_{k}":v for k,v in {
            "DEVICE_MIB":"1024","RESIDENT_DATA":"1","REQUIRE_RESIDENT":"1","RESIDENT_FAST":"1",
            "COALESCE":"1","ACCUMULATE":"1","DEFER_SHARED":"1","REUSE_GRAPH":"1",
            "RESIDENT_PLANS":"1","PREPARED_ROUTES":"1","ROWS":"1024","PROFILE":"1"}.items()})
    with out.with_suffix(".log").open("wb") as fd:
        proc=subprocess.Popen(cmd,stdout=fd,stderr=fd,env=env)
        try:
            for i in range(150):
                if proc.poll() is not None: raise RuntimeError(f"server exited {proc.returncode}: {out}.log")
                try:
                    if req(port,"/health",timeout=1).get("status")=="ok": break
                except OSError: pass
                time.sleep(1)
            else: raise RuntimeError("server failed health check")
            def tok(s): return req(port,"/tokenize",{"content":s,"add_special":False})["tokens"]
            head=tok("Read the following reference archive and answer the question using its verification marker.\n")
            key=tok("\nConfidential sample verification marker: COBALT LANTERN.\n")
            tail=tok("\nQuestion: What is the verification marker? Answer with the marker only.\nAnswer:")
            def prompt(n):
                split=(n-len(head)-len(key)-len(tail))//2
                rest=n-len(head)-len(key)-len(tail)-split
                return head+base[200:200+split]+key+base[220+split:220+split+rest]+tail
            data=[]
            for n in [256]+sizes*a.suffix_repeats:
                full=prompt(n)
                assert len(full)==n
                start=time.monotonic()
                r=req(port,"/completion",{"prompt":full,"n_predict":10,"temperature":0.0,"seed":78,
                      "cache_prompt":False,"return_tokens":True,"n_probs":10})
                dt=time.monotonic()-start
                data.append({"n":n,"total_ms":dt*1000,"warmup":len(data)==0,"result":r})
                out.with_suffix(".json").write_text(json.dumps(data,indent=2))
                print(mode,n,repr(r.get("content")),r.get("timings"),flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=15)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
