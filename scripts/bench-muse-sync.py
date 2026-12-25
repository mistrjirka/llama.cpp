#!/usr/bin/env python3
"""Compare already-running isolated Muse servers. Never starts/stops a service."""
import argparse
import base64
import hashlib
import json
import re
import struct
import subprocess
import threading
import time
import urllib.request
import zlib
from pathlib import Path


def png_url():
    width, height = 320, 160
    pixels = bytearray()
    for y in range(height):
        pixels.append(0)
        for x in range(width):
            color = (255, 255, 255)
            if 25 <= x < 125 and 30 <= y < 130:
                color = (255, 0, 0)
            elif (x - 235) ** 2 + (y - 80) ** 2 < 50 ** 2:
                color = (0, 0, 255)
            pixels.extend(color)
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))
    image = b'\x89PNG\r\n\x1a\n'
    image += chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
    image += chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b'')
    return 'data:image/png;base64,' + base64.b64encode(image).decode()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def api(base, path, body=None, timeout=600):
    request = urllib.request.Request(base.rstrip('/') + '/' + path.lstrip('/'),
                                     data=None if body is None else json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def gpu_mem(uuid):
    if not uuid:
        return None
    raw = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=memory.used',
                                   '--format=csv,noheader,nounits'], text=True, timeout=5)
    return int(raw.strip())


def measure(base, endpoint, payload, uuid):
    values = []
    stop = threading.Event()
    def sample():
        while not stop.is_set():
            try:
                value = gpu_mem(uuid)
                if value is not None:
                    values.append(value)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stop.wait(0.5)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.monotonic()
    try:
        result = api(base, endpoint, payload)
    finally:
        wall = time.monotonic() - start
        stop.set()
        monitor.join(6)
    return result, round(wall, 4), max(values, default=None)


def prepare(base, source, n_prefix, output):
    raw = source.read_bytes()
    source_data = json.loads(raw)
    prefix = source_data['prefix'][:n_prefix]
    assert len(prefix) == n_prefix
    # Retain exact old source excerpts; inject two unambiguous markers at fixed positions.
    numbers = ['816293', '472805']
    for pos, letter, number in zip((n_prefix // 4, n_prefix * 3 // 4), 'AB', numbers):
        tokens = api(base, 'tokenize', {'content': f'\n// BENCHMARK PACKAGE {letter} serial {number}\n',
                                        'add_special': False, 'parse_special': True})['tokens']
        prefix[pos:pos + len(tokens)] = tokens
    marker = 'BENCH_TASK_MARKER_6ce48'
    chat = api(base, 'apply-template', {'messages': [{'role': 'user', 'content': marker}],
                                         'reasoning_effort': 'high', 'chat_template_kwargs': {'reasoning_effort': 'high'}})
    suffix = chat['prompt'].split(marker, 1)[1]
    recall = api(base, 'tokenize', {'content': '\nEnd of reference. List only the two BENCHMARK PACKAGE serial numbers, in order A then B.\n' + suffix,
                                    'add_special': False, 'parse_special': True})['tokens']
    manifest = {'source_sha256': hashlib.sha256(raw).hexdigest(),
                'prefix': prefix, 'tails': source_data['tails'], 'recall': recall, 'expected': numbers}
    with output.open('x') as f:
        json.dump(manifest, f, separators=(',', ':'))
    return manifest


def run(args):
    assert api(args.base, 'health', timeout=5)['status'] == 'ok'
    if args.prepare:
        manifest = prepare(args.base, args.prepare, args.prefix_tokens, args.manifest)
    else:
        manifest = json.loads(args.manifest.read_text())
    assert len(manifest['prefix']) == args.prefix_tokens
    sampling = {'temperature': args.temperature, 'top_p': .95, 'top_k': 64,
                'min_p': 0.0, 'seed': args.seed, 'repeat_penalty': 1.0, 'stream': False}
    with args.output.open('x') as f:
        def save(row):
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            print(json.dumps({k: row[k] for k in ('label', 'wall_s', 'timings', 'peak_gpu_mib') if k in row}), flush=True)
        save({'label': 'header', 'manifest_sha256': digest(manifest), 'sampling': sampling,
              'prefix_tokens': len(manifest['prefix']), 'idle_gpu_mib': gpu_mem(args.gpu_uuid),
              'api_models': api(args.base, 'v1/models')})

        def chat(label, content, max_tokens=256, **extra):
            payload = dict(model=args.model, messages=[{'role': 'user', 'content': content}],
                           reasoning_effort='low', chat_template_kwargs={'reasoning_effort': 'low'},
                           max_tokens=max_tokens, **sampling, **extra)
            r, wall, peak = measure(args.base, 'v1/chat/completions', payload, args.gpu_uuid)
            response = r['choices'][0]
            text = response['message'].get('content') or ''
            save({'label': label, 'payload_sha256': digest(payload), 'wall_s': wall,
                  'peak_gpu_mib': peak, 'timings': r.get('timings', {}),
                  'finish_reason': response['finish_reason'], 'message': response['message'],
                  'answer': text.strip()})

        def complete(label, ids, n):
            payload = dict(prompt=ids, n_predict=n, cache_prompt=True, id_slot=0,
                           ignore_eos=False, return_tokens=True, **sampling)
            r, wall, peak = measure(args.base, 'completion', payload, args.gpu_uuid)
            row = {'label': label, 'payload_sha256': digest(payload), 'wall_s': wall,
                   'peak_gpu_mib': peak, 'timings': r['timings'], 'input_tokens': len(ids),
                   'tokens_cached': r.get('tokens_cached'), 'stop_type': r.get('stop_type'),
                   'content': r.get('content'), 'tokens': r.get('tokens')}
            if label == 'recall':
                row['expected_serials'] = manifest['expected']
                answer = (row['content'] or '').split('<|message|>')[-1]
                row['retrieved_serials'] = re.findall(r'\b[0-9]{6}\b', answer)[-2:]
            save(row)

        chat('code-smoke', 'What does the Python program print? Reply with only the integer.\nxs = [3, 5, 7, 11]\nprint(sum(v*i for i, v in enumerate(xs) if i % 2))')
        chat('vision', [{'type': 'image_url', 'image_url': {'url': png_url()}},
                        {'type': 'text', 'text': 'Name the color and shape on the left and on the right. One line only.'}])
        chat('tool', 'Use the get_temperature tool once to find the temperature in Prague. Do not guess.',
             tools=[{'type': 'function', 'function': {'name': 'get_temperature',
                     'description': 'Get temperature for a city', 'parameters': {'type': 'object',
                     'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}],
             tool_choice='auto')
        prefix = manifest['prefix']
        complete('fill', prefix, 1)
        for label, tail in zip(('cpp', 'python'), manifest['tails']):
            complete(label, prefix + tail, 256)
        complete('recall', prefix + manifest['recall'], 512)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, help='Root of already-running isolated endpoint, without /v1')
    parser.add_argument('--model', default='muse-glimmer-1.5-30b')
    parser.add_argument('--manifest', required=True, type=Path, help='Token IDs shared between both tests')
    parser.add_argument('--prepare', type=Path, help='Existing code-inputs.json, writes manifest on the baseline only')
    parser.add_argument('--prefix-tokens', type=int, choices=[16384, 32768, 100000], default=32768)
    parser.add_argument('--output', type=Path, required=True, help='Fresh JSONL log file')
    parser.add_argument('--gpu-uuid', help='nvidia-smi GPU UUID for sampled whole-device peak VRAM')
    parser.add_argument('--temperature', type=float, default=0.0, help='Use 0 for greedy A/B; 1 for seeded sampling')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--idle-server', action='store_true',
                        help='Confirm the endpoint is for this benchmark and has no user jobs')
    opts = parser.parse_args()
    if not opts.idle_server:
        parser.error('run against an idle isolated server; pass --idle-server when confirmed')
    run(opts)
