# Maximum shared FP16 and Q8 KV on a 12 GB RTX 3060

## Capacity

We ran each model alone on the same RTX 3060. The GPU reported 11,930 MiB
usable. Each model used one sequence, FlashAttention, full attention,
1,024-token batches and 256-token microbatches. There was no draft model,
grammar or automatic fitting. All target layers including output ran on
CUDA. Input embeddings remained mapped on the host.

| KV for keys and values | Largest shared reservation | Next size that failed | Record tokens | Free MiB on Nanbeige at end |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 50,432 | 50,688 | 49,792 | 28 |
| Q8_0 | 91,136 | 91,392 | 90,496 | 6 |

These are measured limits for this build and workload. We used 256-token
steps. A pass requires all 18 requests to finish without prompt truncation.
The reservation includes 640 positions for the chat template, question
and up to 512 output tokens. Nanbeige ran out of CUDA memory at the next
size. Other software using the GPU can lower the limit.

| Weights | FP16 KV per token | Q8_0 KV per token |
| --- | ---: | ---: |
| MiniCPM5-15B-A2.5B Q4_K_XL | 28 KiB | 14.875 KiB |
| SenseNova-Loop-9B original Q6_K | 56 KiB | 29.75 KiB |
| Nanbeige4.3-3B Q6_K | 176 KiB | 93.5 KiB |

These figures cover attention keys and values. SenseNova has additional
recurrent state. Weight quantization stayed fixed for each model.

## Retrieval and speed

| Cache and record tokens | Model | Correct / 18 | Strict / 18 | Initial tok/s | Append tok/s | Decode tok/s | List time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 49,792 | MiniCPM5 | 17 | 17 | 1152 | 740 | 65.7 | 0.40 |
| FP16 49,792 | SenseNova | 17 | 17 | 751 | 572 | 19.8 | 3.12 |
| FP16 49,792 | Nanbeige | 17 | 0 | 558 | 316 | 21.3 | 11.24 |
| Q8 90,496 | MiniCPM5 | 16 | 16 | 773 | 457 | 16.5 | 1.82 |
| Q8 90,496 | SenseNova | 18 | 18 | 624 | 433 | 16.1 | 3.85 |
| Q8 90,496 | Nanbeige | 18 | 1 | 325 | 175 | 7.1 | 31.51 |
| FP16 32,768 | MiniCPM5 | 17 | 17 | 1429 | 978 | 73.1 | 0.39 |
| FP16 32,768 | SenseNova | 18 | 17 | 805 | 641 | 21.0 | 2.94 |
| FP16 32,768 | Nanbeige | 18 | 0 | 751 | 447 | 26.4 | 9.15 |

Correct requires an exact ordered match on the last line containing
six-digit codes. The scorer chooses the line without using the answer key. Strict requires the entire answer
to contain only the right codes, commas and whitespace. We added the
code-line score after inspecting responses with Markdown fences and
trailing notes. The CSV keeps the original last-line result and a score
that ignores a closing fence. The distinction matters for automated use.

### Where the models missed

| Cache and record tokens | Model | Early / 8 | Middle / 8 | Late / 8 | Anywhere in answer line / 24 |
| --- | --- | ---: | ---: | ---: | ---: |
| FP16 49,792 | MiniCPM5 | 8 | 8 | 8 | 24 |
| FP16 49,792 | SenseNova | 7 | 8 | 7 | 24 |
| FP16 49,792 | Nanbeige | 8 | 8 | 8 | 24 |
| Q8 90,496 | MiniCPM5 | 8 | 8 | 8 | 24 |
| Q8 90,496 | SenseNova | 8 | 8 | 8 | 24 |
| Q8 90,496 | Nanbeige | 8 | 8 | 8 | 24 |
| FP16 32,768 | MiniCPM5 | 8 | 8 | 8 | 24 |
| FP16 32,768 | SenseNova | 8 | 8 | 8 | 24 |
| FP16 32,768 | Nanbeige | 8 | 8 | 8 | 24 |

At 49,792 tokens all three found all 24 codes in the distinct pairs.
SenseNova reversed jade and vine (positions 35,256 and 2,840), so we
counted one failed pair and two misplaced codes. MiniCPM5 dropped the
last two codes from one eight-code answer. Nanbeige substituted 441270
for frost on one repeated pair and included extra text on every request.

At 90,496 tokens all three returned the 24 distinct targets in order.
MiniCPM5 ended two eight-code lists after the sixth code, even though
the omitted items were at about 2% and 83% of the document. Both runs
ended normally, well before the generation limit. SenseNova was the only
model to return all 18 answers with exactly the requested format.

Each of the 12 distinct pair questions contributes two code positions.
Each of the 24 names appears once in this subset. The first, middle and
last eight insertions span about 2–30%, 34–63% and 67–95% of the records.
Each requested code must be correct in its requested position. Missing
codes count as misses. The six other requests repeat an eight-code list
and a difficult pair with seeds 42, 137 and 901.

### Interpretation

- One synthetic document per length. Names, six-digit codes, order,
  questions and target offsets match across models. Tokenizers change
  how many distractor lines fit. The client verified that all 24 targets
  occurred in each prompt. The different maximum lengths change the task
  difficulty. A difference across lengths cannot isolate quantization
  error. A small score gap is weak evidence on this sample.
- The initial fill ends 2,048 tokens before the first full request.
  Append measures processing of the next 2,048 tokens after that cached
  prefix. Each rate is one server observation. Decode speed is the median
  across 18 answers. List time measures generation after the first token
  for correct eight-code lists, excluding prompt processing and HTTP.
- We used the model chat templates with thinking disabled and checked
  the settings returned by the servers. All used min-p 0 and repetition
  penalty 1. SenseNova uses top-k 50 from the installed service. Its
  published generation configuration does not specify top-k.
- MiniCPM5 and Nanbeige used the [corrected CUDA build](minicpm5-gate.md).
  The release SenseNova model used its compatible llama.cpp fork at
  `ff88da9c9`. We excluded the vision projector for these text prompts.

| Model | Temperature | Top-p | Top-k | Presence penalty |
| --- | ---: | ---: | ---: | ---: |
| [MiniCPM5](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | 0.7 | 0.80 | 20 | 1.5 |
| [SenseNova](https://huggingface.co/sensenova/SenseNova-Loop-9B/blob/main/generation_config.json) | 1 | 0.95 | 50 | 0 |
| [Nanbeige](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF#3-inference-settings) | 0.6 | 0.95 | 20 | 0 |

## Reproduce

Use an idle GPU. Set `MODEL_DIR` to the parent of the three model
directories if it differs from `~/models`. See [the launcher](compare-chat.sh)
for the filenames. Use a separate output directory for each precision
when testing the same lengths. The 32k control uses a 33,792-position
reservation. Other lengths use the 640-position allowance above.

```sh
export SERVER="$PWD/build/bin/llama-server"
export SENSE_SERVER=/path/to/sensenova/build-cuda/bin/llama-server
runner=experiments/nanbeige/compare-chat.sh
mkdir -p results
for model in mini nan sense; do
    KV=f16 "$runner" results/"$model"-32768 "$model" 32768
    KV=f16 "$runner" results/"$model"-49792 "$model" 49792
    KV=q8_0 "$runner" results/"$model"-90496 "$model" 90496
done
python experiments/nanbeige/compare-results.py results/*.jsonl >compare-chat.csv
```

[Per-request results](compare-chat.csv) include the token offsets in
request order. In the early, middle and late columns each digit represents
one target at that depth, in request order. A one is a correct match. The `present` column ignores order and indicates
whether the requested codes occurred anywhere on the selected line.
