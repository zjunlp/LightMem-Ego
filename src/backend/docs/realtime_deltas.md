# EM²Mem 在线记忆构建与证据回放

本次用 225.13 秒的 IPI_Demo.mp4 测试进程内流式构建器。视频以 2 倍速输入，最后一帧到达后 7.79 秒发布最后一个记忆窗口，20.60 秒后完成查询索引预热。测试使用本机 CPU 和 DMXAPI，不包括网页、网关和持久化任务队列的延迟。

[逐事件时间、同帧对照与问答记录](benchmarks/realtime_deltas_20261219.json) · [问题与参考要点](benchmarks/ipi_questions.json) · [图像传输](image_transport.md)

## 运行策略

- MST 启动脚本默认使用 `EM2MEM_BUILD_PROFILE=realtime`。独立启动 worker 时显式设置此值。切换为 `full` 可使用带语音上下文的完整视觉提示和模型聚合。启动脚本不会覆盖显式设置。
- 在实时模式下，模型只为当前事件的帧编号返回可见变化、动作和物体。服务端校验编号并还原时间和文件路径。默认最多 8 个图像块容纳 16 帧。没有可靠时间戳时保留原有提示路径。
- 进程内构建器让独立的视觉请求与转写并行，写入前合并结果并更新检索文本。任务队列模式下，延迟到达的语音会更新检索文本和受影响的长期记忆窗口。已完成且只依赖图像的标注可以复用。完全重复的语音片段不会创建新事件。
- 归档按文件版本缓存。顺序追加复用旧行，worker 只复制要处理的记录。发布前再次检查窗口成员和事件版本。查询预热允许帧描述向量与主索引并行计算。帧索引失败时继续使用正常选帧策略。

## 真实视频

分辨率 1280 × 720，源视频 30 fps，按 2 fps 采样 451 帧。6 个事件 worker，最多 3 个转写 worker。视觉和问答用 gpt-4.1-mini，转写用 gpt-4o-transcribe，文本向量用 text-embedding-3-small。未启用本地视觉向量。

| 阶段 | 从开始计时 | 相对输入结束 |
| --- | ---: | ---: |
| 视频输入结束 | 112.61 s | 0 |
| 发布最后一个窗口 | 120.41 s | 7.79 s |
| 构建器退出 | 120.56 s | 7.95 s |
| 查询预热完成 | 133.21 s | 20.60 s |

8 个窗口全部发布。按窗口结束时间除以播放倍速计算其理论到达时刻，发布延迟中位数 8.62 秒，最大 13.01 秒。预热合并了中间版本，直接从版本 4 跳到 6，最终加载版本 8。语义和图谱版本均已追平。整片只跑了一次，后续加入的归档优化和帧索引并行预热未计入这组耗时。

36 次转写成功。34 个事件完成视觉标注，共输入 329 帧次（按原始文件去重为 298 帧），232 条观察通过路径和时间校验。上游拒绝了 89.5–90 秒和 184–188.5 秒两段图像请求，保留对应转写和缺口标记。绑定正确不保证描述正确，例如 205 秒附近的文字记忆误提浴室，问答依靠原图识别出三文鱼烤串。

## 同帧对照

从 49.5、90、129 秒开始，各取随后保留的 16 帧，分别包含跌倒、跳高和烤面包。每段重复两轮，交替请求顺序，使用相同图片和模型，不加语音。旧方案要求模型回写路径、时间和完整字段，新方案返回编号和变化。耗时含图像构造、远程请求、解析和校验。

| 指标 | 原格式 | 编号与变化 |
| --- | ---: | ---: |
| 6 次输入 token 合计 | 28,538 | 25,440 |
| 6 次输出 token 合计 | 6,091 | 2,014 |
| 单次耗时中位数 | 12.794 s | 9.248 s |
| 绑定到原帧的观察数 | 81 | 58 |
| 摘要包含主要动作，人工核对 | 6/6 | 6/6 |

输出 token 减少 66.9%，耗时中位数降低 27.7%。这一变化只适用于这 6 对请求，不能直接外推到整片。稀疏描述会丢失部分细节，涉及动作细节或 OCR 时应保留原图证据。

## 归档与问答回归

用这 36 条事件的内容构造 1,500 条记录，时间和 ID 为合成值。归档约 19.2 MB，在默认 32 MiB 缓存预算内。每项交替测试 10 次并断言输出相同。查找待处理事件的中位耗时从 161.578 ms 降至 1.371 ms，计算窗口就绪状态从 164.688 ms 降至 3.786 ms。这是缓存命中场景，不代表超出缓存预算时的磁盘读取性能。用原始 36 条事件离线重建 8 个窗口，逐窗比较的 12 个字段全部一致，字段清单见数据文件。

在同一份记忆上，比较先后顺序时增加较早且相似度接近的候选，询问结尾时保留末帧和前一画面。第 4 题新增 107.5 秒的红衣人画面，纠正了红衣人与面包的顺序。第 7 题覆盖 225 秒的结尾画面，找回 IPIBench 和 IPI-Agent。

| 8 题顺序运行 | 初次 | 选帧调整后 |
| --- | ---: | ---: |
| 人工核对核心事实 | 6/8 | 8/8 |
| 首 token 中位数 | 5.25 s | 5.96 s |
| 问答合计，不含预热 | 44.57 s | 52.51 s |

两次第 8 题均因多模态 HTTP 400 回退到纯文本。复测使用新进程，单独预热约 20.48 秒。两轮使用同一组调试问题，不能作为独立测试集分数。问答延迟未改善，尚需多轮配对隔离上游波动和选帧的影响。

## 复测

从 `src/backend` 运行。先在服务端配置兼容 OpenAI 的地址和凭据，并启用项目 Python 环境。整片和同帧对照会向配置的服务商发送视频内容并产生费用。归档测试只使用本地 CPU。

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/src/HippoRAG/src:$PWD/../../../StreamHarness/src"
export CUDA_VISIBLE_DEVICES="" OPENAI_MODEL=gpt-4.1-mini EM2MEM_LOCAL_LLM_ENABLED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export EM2MEM_BUILD_PROFILE=realtime EM2MEM_TEMPORAL_PACKING=1 EM2MEM_COMPARE_EVENTS=1
export EM2MEM_FRAME_STREAM_MAX_EVENT_SECONDS=10 EM2MEM_FRAME_STREAM_MIN_EVENT_SECONDS=3
export EM2MEM_MST_REFINE_MAX_IMAGES=8 EM2MEM_MST_REFINE_TIMEOUT=45
export EM2MEM_BENCH_ASR_TIMEOUT=20 EM2MEM_OPENAI_TIMEOUT_SECONDS=60
export EM2MEM_TEXT_EMBED_MODEL=text-embedding-3-small EM2MEM_TEXT_EMBED_BACKEND=openai
export EPISODIC_DENSE_BATCH_SIZE=32 EM2MEM_TEXT_EMBED_BATCH_SIZE=128
work=$(mktemp -d)
video=../../../IPI/assets/IPI_Demo.mp4
python scripts/benchmark_video.py "$video" "$work/live" --stage stream --prewarm \
  --realtime --workers 6 --speed 2 --fps 2 --stream-answers \
  --questions-json docs/benchmarks/ipi_questions.json

session="$work/live/sessions/video"
python scripts/benchmark_archive_reads.py "$session/short_term/archive/micro_events_all.jsonl"
python scripts/benchmark_image_transport.py "$session/stream/frames" "$work/pairs.json" \
  --event-model gpt-4.1-mini --paired-events

mkdir "$work/retest"
cp -a "$work/live/sessions" "$work/retest/"
EM2MEM_SEMANTIC_EMBED_CACHE_DIR="$work/live/.cache/semantic" \
  python scripts/benchmark_video.py "$video" "$work/retest" --stage qa --warm-index \
  --stream-answers --questions-json docs/benchmarks/ipi_questions.json
```

当前代码的两次问答均使用更新后的选帧策略。历史对照保存在数据文件中。
