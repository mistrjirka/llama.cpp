"""Measure fresh and cached requests using public streaming chat APIs."""

import argparse
import json
import random
import time
import urllib.request


def inventory():
    rng = random.Random(170924)
    colors = "amber blue green grey white violet red ochre".split()
    towns = "Bristol Oxford Dover Bath Leeds York Exeter Lincoln".split()
    objects = "lamp notebook radio cabinet chair clock table box".split()
    rows = [
        f"Record {i:05d}: an inventory of {rng.choice(colors)} {rng.choice(objects)} units in "
        f"{rng.choice(towns)}, shelf {rng.randrange(10, 99)}. Reference number {rng.randrange(100000, 999999)}.\n"
        for i in range(3737)
    ]
    rows[int(3700 * .18)] = "Record UNIQUE: the access identifier for the BIRCH research cabinet is BIRCH-82749.\n"
    original = (
        "Read this inventory. Your task is to extract the access identifier for the BIRCH research cabinet.\n"
        + "".join(rows[:3700])
        + "\nWhat is the exact access identifier of the BIRCH research cabinet? Start with the exact identifier "
        "on its own line. Then write at least 500 words explaining how a digital camera works. Begin with the lens.\n"
    )
    extended = (
        original + "\nAdditional records:\n" + "".join(rows[3700:])
        + "\nCorrection: the NEW identifier for the BIRCH research cabinet is BIRCH-53108. Start with the NEW "
        "identifier on its own line. Then write at least 500 words explaining how a digital camera works. Begin with the sensor."
    )
    yield "fresh", original, "BIRCH-82749"
    yield "extend", extended, "BIRCH-53108"
    yield "return", original, "BIRCH-82749"


def run(url, model, prompt, expected):
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 128, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
    )
    start = time.monotonic()
    first = last = None
    answer = ""
    stats = {}
    usage = {}
    with urllib.request.urlopen(request, timeout=1200) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            now = time.monotonic()
            usage = event.get("usage") or usage
            stats = event.get("timings") or event.get("fermion_stats") or stats
            if event.get("choices"):
                delta = event["choices"][0].get("delta", {})
                content = delta.get("content") or ""
                if content or delta.get("reasoning_content"):
                    first = now if first is None else first
                    last = now
                answer += content
    if first is None or not usage:
        raise RuntimeError("Missing completion or token usage")
    return {
        "match": answer.strip().startswith(expected), "ttft_s": first - start,
        "stream_tokens_s": (usage["completion_tokens"] - 1)/(last - first) if last > first else None,
        "usage": usage, "server": stats, "answer": answer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Server root URL, without /v1")
    parser.add_argument("--model", help="Default is the first model listed by the server")
    parser.add_argument("--check-replay", action="store_true",
                        help="Require a cache hit on both follow-ups and an identical 128-token return")
    args = parser.parse_args()
    url = args.url.rstrip("/")
    model = args.model
    if not model:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as response:
            model = json.load(response)["data"][0]["id"]
    failures = []
    fresh = None
    for case, prompt, expected in inventory():
        result = run(url, model, prompt, expected)
        print(json.dumps({"case": case, **result}), flush=True)
        if not result["match"]:
            failures.append(f"{case} identifier retrieval failed")
        if args.check_replay:
            if result["usage"].get("completion_tokens") != 128:
                failures.append(f"{case} did not generate 128 tokens")
            if case == "fresh":
                fresh = result["answer"]
            else:
                stats = result["server"]
                if not (stats.get("cache_n") or stats.get("cached_tokens")):
                    failures.append(f"{case} did not report a cache hit")
                if case == "return" and result["answer"] != fresh:
                    failures.append("fresh and cached answers differ")
    if failures:
        raise SystemExit(", ".join(failures))


if __name__ == "__main__":
    main()
