# JPEG transport and temporal coverage

The OpenAI-compatible path uses standard JPEG data URLs. The design takes inspiration from the adaptive grouping in [LLaVA-OneVision-2](https://arxiv.org/html/2605.25979v1#S2.SS2). It uses existing frame differences and complete RGB captures. It requires no bitstream residuals, coordinate-aware encoder or model changes.

For each micro-event, the default limit of eight image blocks accommodates up to 16 source frames. With up to eight captures each image is independent. Above eight, minimize the sum of change scores across paired boundaries subject to the block limit. With 16 captures all consecutive pairs are needed. Scores describe the original stream and can be approximate after frame selection. In full mode each two-frame JPEG labels top and bottom with their original timestamp and path. In realtime mode the labels are local capture IDs, expanded to the same references on the server. The evidence store retains the original captures. An observation is accepted only when both identifiers match a supplied frame. This check cannot verify the description itself.

Single images fit within 768 × 768, paired tiles within 512 × 384 each, with JPEG quality 82. For small text, use individual images by setting `EM2MEM_TEMPORAL_PACKING=0`. This also restores the default event retention cap to eight. Explicit `EM2MEM_FRAME_STREAM_MAX_KEYFRAMES_PER_EVENT` overrides the retention default. A nonpositive `EM2MEM_MST_REFINE_MAX_IMAGES` keeps the existing uncapped mode without pairing. Long-term visual summaries and QA still use separate images. QA defaults to 512 × 512 with quality 85. Compact RGB JPEG thumbnails without additional metadata can pass through unchanged.

The process shares four encoding workers and an LRU with limits of 500 items and 64 MiB of encoded data. Cache identities include file metadata and transformation parameters. Caller-owned PIL images bypass caching. Raw filenames do not key a persistent response cache for multimodal requests.

## IPI demo measurements

[Measurements, answers and manual checks](benchmarks/image_transport_20261219.json) use the previously retained 315 IPI frames. The CPU sample takes 16 evenly spaced entries from the file list and every other entry for the eight-frame case. Bytes cover serialized image blocks plus any tile labels, excluding general prompts and transport headers. Cold means an empty encoded cache with the OS page cache left intact. The table uses medians of 15 runs from the final CPU pass. The baseline micro-event path reads the original JPEG bytes and applies Base64.

| Input | Blocks | Bytes | Cold CPU wall time |
|---|---:|---:|---:|
| Original micro-event, 8 frames | 8 | 1,099,649 | 2.46 ms |
| Single JPEGs, 8 frames | 8 | 366,945 | 45.71 ms |
| Paired JPEGs, 16 frames | 8 | 385,702 | 41.09 ms |
| Original QA, 8 frames | 8 | 234,421 | 55.53 ms |
| New QA, 8 frames | 8 | 213,321 | 19.04 ms |

The QA rows isolate the resize and encoding kernels with identical workers. The baseline kernel intentionally lacks its old wrapper cache. Use the following measurements for the actual wrapper. Run each version in a separate process twice in A/B/B/A order, with 16 cold and warm pairs per process. Median prompt preparation on eight images went from 36.90 to 26.33 ms cold and 3.11 to 1.21 ms warm. In a separate interleaved test loading both implementations in one process, the cold median regressed from 37.94 to 51.73 ms. The cause is unresolved. Time savings depend on worker contention and the host. JPEG recompression adds CPU work in the construction path. Bytes saved do not directly predict provider billing or model latency.

### DMXAPI replay

Use the same eight [questions](benchmarks/ipi_questions.json) and the selected frames from the first post-change run in [the earlier streaming test](benchmarks/streaming_answers_20261217.json). Only screenshots and timestamps are passed, without stored captions. Rotate the call order each question. Each variant is sampled once per question. Timing starts immediately before the streaming API request after encoding. TTFT ends at the first non-whitespace text. A complete answer must supply both requested facts where applicable or correctly reject the unsupported claim. The second question lacked the requested stadium frames in all variants.

| Model and encoding | Complete answers | Median TTFT | Median total |
|---|---:|---:|---:|
| GPT-4.1 mini, original | 7/8 | 5.11 s | 5.23 s |
| GPT-4.1 mini, new | 7/8 | 3.68 s | 3.91 s |
| GPT-4o mini, new | 4/8 | 7.84 s | 7.90 s |

Network, provider load and generation vary. This small replay cannot establish causality or end-to-end retrieval quality. The online model defaults are unchanged.

Before the [numbered visual delta format](realtime_deltas.md) was introduced, three GPT-4.1 mini micro-event calls consumed 16 consecutive retained frames each, starting at 49.5, 90 and 129 seconds. The generated captions identified a fall, high jump and toast preparation. All 7, 16 and 7 returned observations had valid unique frame references within each call. Some frames had no individual description. Wall times of 13.44, 12.83 and 11.44 seconds exceed their respective sample spans. Additional temporal coverage alone does not guarantee real-time processing.

## Reproduction

Run from the backend root with the existing backend environment. Supply the retained IPI frame directory with the original half-second filename convention. The first two commands are CPU-only. The third sends the selected IPI images to the configured provider and incurs API costs. Configure OPENAI_API_KEY and OPENAI_BASE_URL outside the repository.

```bash
export CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD:$PWD/src"
python scripts/benchmark_image_transport.py "$IPI_FRAMES" cpu.json
python scripts/benchmark_prompt_encoding.py "$IPI_FRAMES"
python scripts/benchmark_image_transport.py "$IPI_FRAMES" live.json --models gpt-4.1-mini gpt-4o-mini --event-model gpt-4.1-mini
```

For the isolated wrapper baseline run the same prompt script against the backend from commit 5e2ab60. The saved JSON combines separate QA and event calls with CPU passes, wrapper samples and manual review. The OVO-Bench local checkpoint evaluation is independent of these tests.
