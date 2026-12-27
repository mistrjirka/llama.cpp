"""Measure fresh and cached requests using public streaming chat APIs."""

import argparse
import json
import random
import time
import urllib.request


LENGTHS = {256: (6, 21938), 2000: (73, 74921), 7800: (288, 48731), 8000: (296, 51863),
           8100: (300, 19297), 32000: (1190, 30794), 100000: (3700, 82749), 300000: (11150, 82749)}


def inventory(target=100000):
    count, code = LENGTHS[target]
    rng = random.Random(170924)
    colors = "amber blue green grey white violet red ochre".split()
    towns = "Bristol Oxford Dover Bath Leeds York Exeter Lincoln".split()
    objects = "lamp notebook radio cabinet chair clock table box".split()
    rows = [
        f"Record {i:05d}: an inventory of {rng.choice(colors)} {rng.choice(objects)} units in "
        f"{rng.choice(towns)}, shelf {rng.randrange(10, 99)}. Reference number {rng.randrange(100000, 999999)}.\n"
        for i in range(count + 37)
    ]
    rows[int(count * .18)] = f"Record UNIQUE: the access identifier for the BIRCH research cabinet is BIRCH-{code}.\n"
    original = (
        "Read this inventory. Your task is to extract the access identifier for the BIRCH research cabinet.\n"
        + "".join(rows[:count])
        + "\nWhat is the exact access identifier of the BIRCH research cabinet? Start with the exact identifier "
        "on its own line. Then write at least 500 words explaining how a digital camera works. Begin with the lens.\n"
    )
    if target in (7800, 8100):
        # Cross 8192 early at 8100, or cross both 7936 and 8192 with 512 outputs at 7800.
        original = f"Inventory {code}. " + original
    yield "fresh", original, f"BIRCH-{code}"
    if target not in (100000, 300000):
        return
    extended = (
        original + "\nAdditional records:\n" + "".join(rows[count:])
        + "\nCorrection: the NEW identifier for the BIRCH research cabinet is BIRCH-53108. Start with the NEW "
        "identifier on its own line. Then write at least 500 words explaining how a digital camera works. Begin with the sensor."
    )
    yield "extend", extended, "BIRCH-53108"
    yield "return", original, "BIRCH-82749"


def cached_tokens(stats, usage):
    counts = (stats.get("cache_n"), stats.get("cached_tokens"),
              (usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
    # Some servers ignore cache_prompt. Any reported hit rules out a fresh run.
    return max((n for n in counts if isinstance(n, int) and n >= 0), default=None)


def sampling_options(mode, seed):
    options = {} if seed is None else {"seed": seed}
    if mode == "greedy":
        options["temperature"] = 0
    elif mode in ("native", "matched"):
        options.update(temperature=0.6, top_p=0.95)
        if mode == "matched":
            options.update(samplers=["temperature", "top_p"], top_k=0, min_p=0.0, repeat_penalty=1.0)
    elif mode != "server":
        raise ValueError(f"Unknown sampling mode: {mode}")
    return options


def run(url, model, prompt, expected, fresh_only=False, intervals=False, *,
        sampling="server", seed=None, max_tokens=128):
    options = sampling_options(sampling, seed)
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps({
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True, **options,
            **({"cache_prompt": False} if fresh_only else {}),
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(),
    )
    start = time.monotonic()
    first = last = None
    events = 0
    gaps_ms = []
    answer = ""
    stats = {}
    usage = {}
    with urllib.request.urlopen(request, timeout=2500) as response:
        for raw in response:
            if not raw.startswith(b"data:"):
                continue
            payload = raw[5:].strip()
            if payload == b"[DONE]":
                break
            now = time.monotonic()
            event = json.loads(payload)
            usage = event.get("usage") or usage
            stats = event.get("timings") or event.get("fermion_stats") or stats
            if event.get("choices"):
                delta = event["choices"][0].get("delta", {})
                content = delta.get("content") or ""
                if content or delta.get("reasoning_content"):
                    events += 1
                    first = now if first is None else first
                    if intervals and last is not None:
                        gaps_ms.append((now - last) * 1000)
                    last = now
                answer += content
    end = time.monotonic()
    if first is None or not usage:
        raise RuntimeError("Missing completion or token usage")
    cached = cached_tokens(stats, usage)
    prompt_tokens = usage.get("prompt_tokens")
    return {
        **({"content_intervals_ms": gaps_ms} if intervals else {}),
        "sampling_mode": sampling, "sampling_request": options, "requested_tokens": max_tokens,
        "content_events": events,
        "stream_events_s": (events - 1)/(last - first) if last > first else None,
        "cached_tokens": cached,
        "fresh_prompt_tokens_s": prompt_tokens/(first - start) if cached == 0 and prompt_tokens and first > start else None,
        "stream_s": last - first, "tail_s": end - last, "wall_s": end - start,
        "match": answer.strip().startswith(expected), "ttft_s": first - start,
        "stream_tokens_s": (usage["completion_tokens"] - 1)/(last - first) if last > first else None,
        "usage": usage, "server": stats, "answer": answer,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Server root URL, without /v1")
    parser.add_argument("--model", help="Default is the first model listed by the server")
    parser.add_argument("--intervals", action="store_true",
                        help="Include milliseconds between consecutive content events. One event can contain several tokens.")
    parser.add_argument("--sampling", choices=("server", "native", "matched", "greedy"),
                        help="Default server leaves sampling unspecified. Native requests 0.6 and top-p 0.95. "
                             "Matched also selects temperature then top-p only on llama-server. "
                             "Greedy requests zero temperature for historical tests.")
    parser.add_argument("--seed", type=int, help="Optional server sampling seed")
    parser.add_argument("--max-tokens", type=int, default=128, help="Requested output length (default 128)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fresh-only", type=int, choices=LENGTHS,
                      help="Run one uncached inventory at the approximate length and require zero reported cached tokens")
    mode.add_argument("--check-replay", action="store_true",
                      help="Require two cache hits and identical return text. Use greedy or a fixed seed.")
    parser.add_argument("--replay-length", type=int, choices=(100000, 300000),
                        help="Approximate length for the original, edit and return sequence (default 100000)")
    parser.add_argument("--cold-start", action="store_true",
                        help="Require zero cached tokens on the first request of a replay")
    args = parser.parse_args()
    if args.replay_length and args.fresh_only:
        parser.error("--replay-length and --fresh-only select different workloads")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.check_replay and args.sampling not in (None, "greedy") and args.seed is None:
        parser.error("--check-replay requires --seed when sampling is not greedy")
    sampling = args.sampling or ("greedy" if args.check_replay else "server")
    url = args.url.rstrip("/")
    model = args.model
    if not model:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as response:
            model = json.load(response)["data"][0]["id"]
    failures = []
    fresh = None
    for case, prompt, expected in inventory(args.fresh_only or args.replay_length or 100000):
        cold = case == "fresh" and (args.fresh_only is not None or args.cold_start)
        result = run(url, model, prompt, expected, fresh_only=cold, intervals=args.intervals,
                     sampling=sampling, seed=args.seed, max_tokens=args.max_tokens)
        print(json.dumps({"case": case, **result}), flush=True)
        if not result["match"]:
            failures.append(f"{case} identifier retrieval failed")
        if (args.check_replay or args.fresh_only) and result["usage"].get("completion_tokens") != args.max_tokens:
            failures.append(f"{case} did not generate {args.max_tokens} tokens")
        if cold and result["cached_tokens"] != 0:
            failures.append(f"expected zero cached tokens, got {result['cached_tokens']}")
        if args.fresh_only:
            break
        if args.check_replay:
            if case == "fresh":
                fresh = result["answer"]
            else:
                if not result["cached_tokens"]:
                    failures.append(f"{case} did not report a cache hit")
                if case == "return" and result["answer"] != fresh:
                    failures.append("fresh and cached answers differ")
    if failures:
        raise SystemExit(", ".join(failures))


if __name__ == "__main__":
    main()
