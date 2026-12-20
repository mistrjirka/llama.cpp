"""Evaluate the OpenBMB general-task presets using the server's rendered chat template."""

import argparse
import json
import math
import re

from probe_common import post, shipment_prefix


def render(body, think):
    template = post(
        "apply-template",
        messages=[{"role": "user", "content": body}],
        chat_template_kwargs={"enable_thinking": think},
    )["prompt"]
    # MiniCPM5 adds the BOS in the tokenizer, not in the server's rendered text.
    suffix = "<think>\n" if think else "<think>\n\n</think>\n\n"
    expected = (
        "<|im_start|>user\n" + body + "<|im_end|>\n<|im_start|>assistant\n" + suffix
    )
    assert template == expected, (template[:50], template[-60:])
    ids = post("tokenize", content=template, add_special=True, parse_special=True)[
        "tokens"
    ]
    assert ids[:2] == [0, 130072], ids[:5]
    return ids


def score(answer, want):
    lines = answer.strip().splitlines()
    final = re.findall(r"\b\d{6}\b", lines[-1]) if lines else []
    strict = re.fullmatch(r"\s*,\s*".join(want), answer.strip()) is not None
    return {
        "last_line_codes": final,
        "last_line_correct": final == want,
        "strict": strict,
    }


def ask(indices, seed, think=False):
    label = "+".join(names[i] for i in indices)
    request = ", ".join(names[i] for i in indices)
    question = (
        "\n\nGive the six-digit tracking numbers for the priority shipments "
        f"in this order: {request}. Return only the codes in order, separated by commas."
    )
    prompt = render(records + question, think)
    settings = (
        {
            "temperature": 1.0,
            "top_p": 0.95,
            "min_p": 0.0,
            # Keep the measured llama.cpp defaults even on a direct-mode server.
            "top_k": 40,
            "presence_penalty": 0.0,
            "repeat_penalty": 1.0,
        }
        if think
        else {
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repeat_penalty": 1.0,
        }
    )
    if not args.load_prefix and seed == 42 and not think and len(indices) == 8:
        warm = post(
            "completion",
            prompt=prompt[:-2048],
            seed=seed,
            n_predict=1,
            cache_prompt=True,
            **settings,
        )
        print(json.dumps({"test": "fill", "timings": warm["timings"]}), flush=True)
        if args.save_prefix:
            post("slots/0?action=save", filename=args.save_prefix)
            return
    out = post(
        "completion",
        prompt=prompt,
        seed=seed,
        n_predict=512,
        return_tokens=True,
        cache_prompt=True,
        **settings,
    )
    active = out["generation_settings"]
    for k, v in settings.items():
        assert math.isclose(active[k], v, abs_tol=0.00001), (k, active[k], v)
    t = out["timings"]
    assert not out.get("truncated") and t["cache_n"] + t["prompt_n"] == len(prompt)
    text = out["content"]
    complete = not think or "</think>" in text
    answer = text.split("</think>")[-1].strip() if complete else ""
    actual = re.findall(r"\b\d{6}\b", answer)
    want = [str(codes[i]) for i in indices]
    row = dict(
        test=label,
        think=think,
        seed=seed,
        settings={
            k: active.get(k)
            for k in (
                "temperature",
                "top_p",
                "min_p",
                "top_k",
                "presence_penalty",
                "repeat_penalty",
                "samplers",
            )
        },
        cache=t["cache_n"],
        new=t["prompt_n"],
        pp=t["prompt_per_second"],
        tg=t["predicted_per_second"],
        n=t["predicted_n"],
        draft_n=t.get("draft_n", 0),
        accepted=t.get("draft_n_accepted", 0),
        want=want,
        found=actual,
        exact=actual == want,
        complete=complete,
        stop=out.get("stop_type"),
        answer=answer,
        ids=out["tokens"],
        **score(answer, want),
    )
    print(json.dumps(row), flush=True)


parser = argparse.ArgumentParser(description=__doc__)
modes = parser.add_mutually_exclusive_group()
modes.add_argument(
    "--save", metavar="NAME", help="Save the slot after the first direct list"
)
modes.add_argument(
    "--restore", metavar="NAME", help="Restore the slot and repeat two direct questions"
)
modes.add_argument(
    "--short",
    action="store_true",
    help="Repeat direct questions with 8192 tokens of records",
)
modes.add_argument(
    "--save-prefix", metavar="NAME", help="Save only the 108080-token warmup, then exit"
)
modes.add_argument(
    "--load-prefix",
    metavar="NAME",
    help="Restore the identical warmup before testing both modes",
)
args = parser.parse_args()
params = (8192, 128, 344) if args.short else (110080, 1800, 4480)
names, codes, prefix, _ = shipment_prefix(*params)
records = post("detokenize", tokens=prefix)["content"].strip()
for name, code in zip(names, codes):
    assert f"Priority shipment {name} has tracking number {code}." in records
seeds = [42, 137, 901]
if args.load_prefix:
    restored = post("slots/0?action=restore", filename=args.load_prefix)
    assert restored["n_restored"] == 108080
if args.save_prefix:
    ask(range(8), seeds[0])
elif args.restore:
    post("slots/0?action=restore", filename=args.restore)
    ask(range(8), 137)
    ask((5, 11), 42)
elif args.short:
    for seed in seeds:
        ask(range(8), seed)
        ask((5, 11), seed)
else:
    for seed in seeds:
        ask(range(8), seed)
        if args.save and seed == seeds[0]:
            post("slots/0?action=save", filename=args.save)
    for seed in seeds:
        ask((5, 11), seed)
    for seed in seeds:
        ask(range(8), seed, True)
        ask((5, 11), seed, True)
