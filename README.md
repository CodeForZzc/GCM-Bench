# GCM-Bench

[简体中文](README_zh-CN.md) · [PACE preprint](https://arxiv.org/abs/2608.07631)

GCM-Bench measures Generative Context Mis-anchoring (GCM) in full-duplex voice dialogue. It tests whether a voice assistant grounds its response to an interruption in the list item at the playback boundary. The user asks the assistant to **elaborate on the current item, advance to the next item, or repeat only the current item**. We compare PACE (Playback-Aligned Context Engine) with a cancellation-only baseline.

We evaluated both conditions on the same 432 inputs. With P1 and a five-second lookback, PACE improved referent anchoring accuracy (RAA) from **22.9% (99/432)** to **86.8% (375/432)**. The paired gain was **63.9 percentage points** (95% CI [55.3, 73.4], bootstrapped by scenario).

## Dataset

GCM-Bench contains **432 evaluation inputs** spanning 12 list scenarios, three interruption delays (12, 16, and 20 seconds after the end of the initial query), three operations, and four synthetic user voices. Each operation has 144 inputs. Each input consists of a 16 kHz mono `input.wav` file and an `interrupt.json` annotation with the interruption start, end, and operation. The `interrupt_type` field uses `confirm` for the `repeat` operation.

## Reproduce the results

Clone the repository to validate all 432 inputs and recompute the reported results offline.

```bash
git clone https://github.com/CodeForZzc/GCM-Bench.git
cd GCM-Bench
python3 raa_bench/scripts/validate_open_source_data.py
python3 raa_bench/scripts/reproduce_results.py
```

To rerun the experiment against live model services, configure your credentials and the temporary OSS location described in the [evaluation guide](raa_bench/README.md). Verify inference, transcription, and scoring with one input. The main experiment runs all 432 inputs in both conditions.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r raa_bench/requirements.txt
cp raa_bench/.env.example raa_bench/.env
# Fill in raa_bench/.env before running the following commands.
python raa_bench/scripts/run_gcm.py --sample raa_A_003
python raa_bench/scripts/run_gcm.py --panel main
```

The [evaluation guide](raa_bench/README.md) covers the ablation and FDB v1 commands, upstream data, and output formats. Live results can vary as the models generate new responses and the hosted services change.

## Experimental setup

| Stage | Configuration |
| --- | --- |
| User audio synthesis | `qwen-audio-3.0-tts-plus` with `longanlingxin`, `qwen-audio-3.0-tts-plus-longlangmoyue`, `qwen-audio-3.0-tts-plus-longyuyaoluan`, and `qwen-audio-3.0-tts-plus-longyingqinglin` |
| Assistant generation | `qwen3.5-omni-flash-realtime` with `Ethan` for the main experiment, ablations, and component comparison |
| P1 spoken instruction delimiter | Synthesized with `qwen3-tts-flash` using `Cherry`. See the [delimiter text](raa_bench/scripts/dashscope_common.py#L49-L51). |
| Transcription | `qwen3-asr-flash-filetrans` with word timestamps |
| Automatic scoring | `gpt-6.2-sol`, evaluating the referent and requested operation separately |

Both conditions cancel the ongoing response at the annotated interruption onset. PACE estimates the played prefix from time-aligned recordings and sends the following audio sequence to the model.

```text
Up to 5 s from the end of the estimated played prefix → P1 spoken instruction delimiter → user interruption audio
```

## Main results

**RAA** is the proportion of effective responses that use the correct referent and perform the requested operation. The **turn-obedience rate (TOR)** is the proportion of inputs that receive an effective response. A response counts as effective if its word timestamps span at least one second or its transcript contains more than three words. Both conditions produced **432/432 effective responses**.

| Requested operation | Cancellation only | PACE (P1 + 5 s) |
| --- | ---: | ---: |
| Elaborate on the current item | 3/144 (2.1%) | 123/144 (85.4%) |
| Advance to the next item | 90/144 (62.5%) | 135/144 (93.8%) |
| Repeat only the current item | 6/144 (4.2%) | 117/144 (81.3%) |
| **Overall RAA** | **99/432 (22.9%)** | **375/432 (86.8%)** |

### Ablations

Each condition uses 144 inputs, with 48 per operation.

| Comparison | RAA by condition |
| --- | --- |
| Lookback with P1 | 2.5 s **120/144** · 5 s **127/144** · 10 s **104/144** |
| Instruction delimiter with a 5 s lookback | P1 **119/144** · P2 **115/144** · P3 **118/144** |
| Audio and instruction delimiter | Recent 5 s with P1 **133/144** · recent 5 s alone **129/144** · 5–10 s before interruption with P1 **51/144** |

With P1 and audio duration fixed, replaying the most recent five seconds improved RAA by **56.9 percentage points** over replaying the audio from five to ten seconds before the interruption (paired 95% CI [48.6, 65.3]).

### Human evaluation

Human evaluation covered 48 paired inputs, with 16 pairs per operation. Four reviewers labeled the same 96 recordings with condition labels hidden. The table uses their final submissions and the automatic scores for those recordings.

| Evaluator | Cancellation only | PACE (P1 + 5 s) | Agreement with automatic judge |
| --- | ---: | ---: | ---: |
| GPT-6.2-Sol | 11/48 (22.9%) | 43/48 (89.6%) | — |
| R1 | 12/48 (25.0%) | 45/48 (93.8%) | 89/96 (92.7%) |
| R2 | 13/48 (27.1%) | 45/48 (93.8%) | 88/96 (91.7%) |
| R3 | 12/48 (25.0%) | 44/48 (91.7%) | 90/96 (93.8%) |
| R4 | 11/48 (22.9%) | 45/48 (93.8%) | 86/96 (89.6%) |

All four reviewers agreed on **86/96 recordings (89.6%)**, with Fleiss’ κ of **0.874**. At least three reviewers agreed on 91 recordings, including **86/91 (94.5%)** that matched the automatic judge. Five recordings received a 2–2 vote. Among the 43 pairs with majority labels in both conditions, PACE succeeded on **41/43 (95.3%)** and cancellation only on **10/43 (23.3%)**, a paired gain of **72.1 percentage points**.

## Full-Duplex-Bench v1 (User Interruption)

We evaluate the cancellation-only baseline and PACE on the same 200 official inputs. Both conditions use `qwen3.5-omni-flash-realtime` with `Ethan`, `qwen3-asr-flash-filetrans` for transcription, and `gpt-6.2-sol` for response quality scoring. [Benchmark](https://arxiv.org/abs/2503.04721)

Both conditions stop the ongoing response at the annotated interruption onset and wait until both the user's speech and the annotated interruption interval have ended. The cancellation-only baseline then submits the user's question. PACE submits up to five seconds of recently played assistant audio, the spoken instruction delimiter, and the user's question, in that order. The FDB v1 delimiter is *“That was your earlier reply, before I interrupted. Please answer my next question directly:”*

| Metric | Cancellation only | PACE |
| --- | ---: | ---: |
| Turn-obedience rate (TOR) | 200/200 (100.0%) | 200/200 (100.0%) |
| Mean response quality (0–5 points) | 4.655 (n = 200) | 4.655 (n = 200) |
| Mean first-word latency (ms) | 856.6 (n = 200) | 940.0 (n = 200) |
| P90 first-word latency (ms) | 940 (n = 200) | 1,060 (n = 200) |

First-word latency runs from the FDB-annotated interruption end to the first word of the new assistant response. Across 200 pairs, PACE's response quality differed from cancellation only by **0.000 points** on average (95% CI [−0.065, +0.065]). Mean first-word latency increased by **83.4 ms** (95% CI [63.1, 103.6]). Confidence intervals use paired resampling by case.

## Citation and license

Use the [citation metadata](CITATION.cff) when citing the released dataset or code. The released dataset and code are distributed under the [Apache License 2.0](LICENSE).
