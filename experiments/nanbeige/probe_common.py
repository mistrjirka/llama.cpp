import json
import subprocess
import urllib.request as u


def post(url, **d):
    return json.load(
        u.urlopen(
            u.Request(
                "http://127.0.0.1:19245/" + url,
                data=json.dumps(d).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=1200,
        )
    )


def mem():
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        .decode()
        .strip()
    )


def tok(x):
    return post("tokenize", content=x, add_special=False)["tokens"]
