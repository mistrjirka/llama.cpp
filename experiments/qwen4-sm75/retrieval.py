#!/usr/bin/env python3
"""Paired non-production 100k retrieval smoke with top token probabilities."""
import argparse, json, os, pathlib, re, socket, subprocess, time, urllib.request

parser=argparse.ArgumentParser()
parser.add_argument("modes",nargs="+",choices=("off","narrow","wide"))
parser.add_argument("--split",default="60,40")
parser.add_argument("--depth",type=int,default=100000)
parser.add_argument("--tag",default="")
parser.add_argument("--kv",default="f16",choices=["f16","q8_0"])
args=parser.parse_args()
root=pathlib.Path(__file__).resolve().parents[2]
bin_dir=pathlib.Path(os.environ.get("QWEN_TEST_BIN_DIR",str(root/"local-bin")))
results=root.parent/"qwen4-v100-100k-20261219"
model=pathlib.Path.home()/"models/Qwen4-35B-A3B/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf"
pname=f"retrieval-{args.depth}-{args.split.replace(',','-')}"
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
def request(port,path,obj=None,timeout=400):
    data=None if obj is None else json.dumps(obj).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{port}{path}",data,{"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        return json.load(response)
def make_prompt(port):
    def tok(s): return request(port,"/tokenize",{"content":s,"add_special":False})["tokens"]
    texts=[p.read_text(errors="replace")[:20000] for p in sorted((root/"docs").rglob("*.md"))[:100] if p.stat().st_size>500]
    body=[]
    for i, t in enumerate(texts):
        body+=tok(f"\nReference document {i}\n{t}\n")
        if len(body)>=args.depth: break
    if not body: raise RuntimeError("No text fixture")
    while len(body)<args.depth: body+=body
    header=tok("Read the following reference archive and answer the question using its verification marker.\n")
    key=tok("\nConfidential sample verification marker: COBALT LANTERN.\n")
    query=tok("\nQuestion: What is the verification marker? Answer with the marker only.\nAnswer:")
    cut=args.depth*2//5
    remain=args.depth-len(header)-len(key)-len(query)-cut
    return header+body[:cut]+key+body[cut:cut+remain]+query
for mode in args.modes:
    gate()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    env=dict(os.environ,LD_LIBRARY_PATH=str(bin_dir),GGML_CUDA_QWEN4_SM75_SPARSE=mode,
             CUDA_VISIBLE_DEVICES="GPU-1d64d3a4-4aea-87ec-9048-33a5217efd79,GPU-30acbf2b-a41a-8b88-e298-fe66c4138b29")
    path=results/f"{pname}-{mode}{args.tag}"
    cmd=[str(bin_dir/"llama-server"),"-m",str(model),"--host","127.0.0.1","--port",str(port),
         "-ngl","all","-sm","layer","-ts",args.split,"-fit","off","-fa","on","-c",str(args.depth+2048),"-lzm","off",
         "-np","1","-t","12","-b","1024","-ub","512","--no-warmup","--no-mmproj","-cram","0","-ctk",args.kv,"-ctv",args.kv]
    with path.with_suffix(".log").open("wb") as out:
        p=subprocess.Popen(cmd,stdout=out,stderr=out,env=env)
        try:
            for _ in range(150):
                if p.poll() is not None: raise RuntimeError(f"Server exited: {p.returncode}")
                try:
                    if request(port,"/health",timeout=1).get("status")=="ok": break
                except OSError: pass
                time.sleep(1)
            else: raise RuntimeError("Health endpoint not ready")
            fixture=results/f"{pname}-tokens.json"
            if fixture.exists(): prompt=json.loads(fixture.read_text())
            else:
                prompt=make_prompt(port)
                fixture.write_text(json.dumps(prompt))
            assert len(prompt)==args.depth
            res=request(port,"/completion",{"prompt":prompt,"n_predict":12,"temperature":0.0,"seed":78,"n_probs":10,"post_sampling_probs":False,"cache_prompt":False,"return_tokens":True})
            path.with_suffix(".json").write_text(json.dumps(res,indent=2))
            print(mode,repr(res.get("content")),res.get("timings"),"marker_ok",bool(re.search("cobalt lantern",res.get("content",""),re.I)),flush=True)
        finally:
            p.terminate()
            try: p.wait(timeout=15)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
