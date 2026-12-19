# ProStream Duplex

这个私有 Harness 使用本地 ProStream V4.3 step564 进行逐帧主动观测。用户随时可以用文字或麦克风插话。提问、播放回答和新帧采集可以同时进行。图像和文字由 Qwen3-VL-8B 处理，语音识别、端点检测、打断和语音合成都由 Harness 处理。模型权重保持不变。

交互借鉴 [Skydive 介绍](https://openai.com/index/meet-skydive/) 中的连续视频输入和用户接管思路，范围限于观察、播报和问答，不控制电脑。200 ms 是本项目的响应目标，实测按各阶段分别计时。

[测量方法和实测结果](../../docs/prostream_duplex.md) · [平台接入](../../docs/platform_v2.md) · [网页组件](../../../clients/web/src/harness_plugins/prostream_duplex/)

## 本机启动

1. 用[后端环境](../../README.md)的 Python 运行平台。语音和评测用 Python 3.12，评测还用到 OpenCV、httpx、支持 `proxy=None` 的 websockets 以及 ffmpeg。
2. 准备独立的 ProStream 推理环境及源代码。验证环境为 Linux、A100、Python 3.10、torch 2.5.1+cu124、transformers 4.57.1、peft 0.17.1、flash-attn 2.7.3。底座为 Qwen3-VL-8B-Instruct，适配器目录需要有处理器和 `PROSTREAM_EXPORT_COMPLETE.json`。进程校验 run_id、step、导出状态及控制 token。
3. 在仓库根目录执行下列命令。将四个环境变量改为本机路径。在已有前端依赖的环境可跳过 `pnpm install`。

```bash
(
  cd src/clients/web
  pnpm install --frozen-lockfile
  VITE_API_BASE_URL=/api VITE_PUBLIC_PLAYGROUND=0 pnpm exec vite build
)
cd src/backend
export LIGHTMEM_PROSTREAM_PYTHON=/path/to/prostream/bin/python
export LIGHTMEM_PROSTREAM_HOME=/path/to/Qwen3-VL/qwen-vl-finetune
export LIGHTMEM_PROSTREAM_BASE=/path/to/Qwen3-VL-8B-Instruct
export LIGHTMEM_PROSTREAM_ADAPTER=/path/to/PROSTREAM_V4_3_STAGE1_TARGETED_FRESH_LORA_R64_step564

# 语音可选。仅首次准备资源需要联网，也可通过 --cache 指定本地发布包目录。
python -m pip install -r requirements-duplex.txt
python scripts/prepare_duplex_voice.py "$HOME/models/lightmem-duplex"
export LIGHTMEM_PROSTREAM_VOICE="$HOME/models/lightmem-duplex"

python scripts/serve_duplex.py --device 0 --port 17865 --sample /path/to/video.mp4
```

仅用视频和文字时，跳过语音三行并取消 `LIGHTMEM_PROSTREAM_VOICE`。`--sample` 仅共享管理员选择的这一个视频，可省略。程序校验 GPU 编号并绑定 UUID。模型从本地加载，首个会话建立时才分配显存。最后一个会话关闭会终止推理进程，下一次启动有冷启动开销。

打开 [本机工作台](http://127.0.0.1:17865/#/playground?harness=prostream_duplex&source=sample)。远程使用时在浏览器所在的电脑执行 `ssh -N -L 17865:127.0.0.1:17865 a100`，将 `a100` 换成实际 SSH 别名。服务仅监听回环地址，静态页面和 `/api` 在同一端口，WebSocket 也走这个连接。此启动方式供同一信任边界内的本机用户使用，不提供多用户身份隔离。不要把端口直接暴露到公网。

- 可选演示视频、本地文件、摄像头、屏幕共享。浏览器对视频采样，麦克风单独授权。视频文件的音轨不会当作麦克风问题送入。点击“开始观测”后，可修改持续观察指令或直接提问。
- 打开语音输出、麦克风，再在播报中说话。也可以点击打断。用耳机可以减少扬声器回声误触发。语音依赖本地 CPU 模型，中文和英文均可用。
- “在线记忆”显示会话内的信息。可问“第六十五秒发生了什么”“第 67 秒和第 70 秒有什么区别”或“What happened five seconds ago?”。涉及历史画面的回答会标出实际送入模型的帧时间。重置、向后拖动进度、切换视频或结束会话会清理当前流的上下文。
- “原始决策”可查看最近 1024 条已完成的主动观测，含原文、token ID、时刻、控制耗时、上下文滚动和后台状态。需要存档时在断开或重置前导出 JSONL。长测请使用评测脚本保存每一步。

## 运行边界

| 部分 | 责任 |
| --- | --- |
| [factory.py](factory.py)、[adapter.py](adapter.py) | 注册本地模型，接入会话、观测、提问、记忆及事件协议。单独处理可打断的对话和持续运行的观测。 |
| [engine.py](engine.py)、[worker.py](worker.py)、[protocol.py](protocol.py) | 用一个本机子进程加载一份权重。通过 socketpair 传 JSON 控制头和原始图像字节。模型在 token 边界切换任务，提问优先。不同会话和不同通道不共享 KV。 |
| [native.py](native.py)、[decode.py](decode.py)、[vision.py](vision.py) | 原生三态主动决策、被动视觉问答、增量 KV 和 CUDA 图。按真实前缀长度计算注意力，每一轮独立写入结束 token 和模板后缀。 |
| [memory.py](memory.py) | 保存最新画面、最多 240 个图像锚点（总预算 24 MiB）和 256 条观察或对话。检索只使用已到达的时间点。 |
| [time_refs.py](time_refs.py) | 在检索副本中解析时间码、数字以及常用中英文口述分秒。发给模型的问题保留转写原文。 |
| [voice.py](voice.py)、[speech_models.py](speech_models.py) | CPU Silero VAD、Zipformer 中英文 ASR、Matcha + Vocos TTS。麦克风起声触发打断，音频队列按轮次失效。 |
| [api/duplex.py](../../api/duplex.py) | 单条双向连接承载图片、PCM、命令和增量输出。收包路径不等待完整生成。 |

主动观测保留每次真实模型判断。`silence`、`suppress`、`answer`、截断和格式错误都能在原始记录中核对。没有按文本去重、语义过滤、播报冷却或二次模型改写。发言权只影响前台输出，例如用户说话时后台观测仍可写入记忆，记录带 `muted=true`。用户明确打断的生成可以提前终止。语音仅缓存会话内最多 12 个短开头的音频，同一句再次生成时仍然播放。

持续观察的 KV 从 4096 token 按需增长，默认上限 98304。可通过 `--context` 设置 2048 到 131072 的上限。达到边界后建立新上下文，同时附上最近至多四条观察，并记录 `metrics.rolled`。重建会改变后续模型判断。问答使用独立的临时上下文，默认加速路径最多 8192 token，不把对话插入主动观察的 KV。按时刻检索最多四个目标，图像最多向前回退两秒，记录最多回退三秒。指定时间完全没有证据时，返回标明来源的 `NO_EVIDENCE`。

常见横竖屏的视觉编码、逐 token 解码、结束后缀和常见长度的帧输入使用预热图。未命中的输入仍走动态计算。`LIGHTMEM_PROSTREAM_VISUAL_GRAPH=0` 关闭视觉图，`LIGHTMEM_PROSTREAM_GRAPH=0` 关闭全部图。活动客户端至多两个，显存随每个会话的上下文增长。过载时仅保留最新待处理帧，已合并的输入计入统计，不生成虚构的决策。默认 1 FPS，浏览器可设 0.2–5 FPS，长视频或共享显卡优先使用较低帧率。

语音路径每包 32 ms，起声检测最短 64 ms，主端点检测保留 224 ms 的静音窗口。独立的短停顿检测允许提前计算一次问答和首个短语，只有最终转写、当前画面和检索记录全部一致时才交付。继续说话或证据变化会取消草稿。试听、草稿和被打断的问答均不会写入问答记忆。

主动通道遵循检查点的三态协议。用户提问使用独立的被动问答模板，在该通道禁用两个主动控制 token，可在最终事件的 `evidence` 查看输入帧的时间和类型。评测原生主动能力时只比较 `lane=watch` 的决策。

## 集成与协议

常规平台在 `LIGHTMEM_ENABLE_PROSTREAM=1` 且关闭公开模式时注册此 Harness。请只使用一个平台进程，设置上文四项路径和 `LIGHTMEM_PROSTREAM_DEVICE`，可选 `LIGHTMEM_PROSTREAM_CONTEXT`、`LIGHTMEM_PROSTREAM_VOICE`。`serve_duplex.py` 会自动设定开关和设备。该脚本只提供平台 v2 与当前 Web 构建，其他依赖旧服务的页面仍需原有部署。

在本地服务上使用 `POST /api/v2/sessions`，请求体示例如下。标准平台去掉路径开头的 `/api`。

```json
{
  "harness_id": "prostream_duplex",
  "transport_id": "duplex_ws",
  "runtime": {
    "proactive": true,
    "watch": "每当画面中开始一个新动作时，用一句中文告诉我正在做什么。"
  }
}
```

使用返回的 `session.session_id` 连接 `/api/v2/sessions/{session_id}/duplex`。单会话只允许一条活动连接。收到 `ready` 后可发送下表中的消息。

| 类型 | 载荷 |
| --- | --- |
| 二进制 | 13 字节头 `struct.pack("!BId", kind, sequence, t)` 加媒体本体。`sequence` 是 uint32，`t` 是以秒为单位的 float64。类型 1 为 JPEG、2 为单声道 16 kHz PCM16LE、3 为 PNG、4 为仅供提问的 JPEG 快照。 |
| 控制 JSON | `{"type":"watch","text":"…","reset":false}` 修改指令。空文本暂停主动观察，`reset:true` 同时重置时间轴和在线记忆。图像时间须递增。 |
| 交互 JSON | `{"type":"query","text":"…","sequence":9}` 提问。`{"type":"interrupt"}` 停止输出。`{"type":"voice","enabled":true}` 开启语音。`{"type":"mic.stop"}` 结束输入。`{"type":"ping"}` 保活。 |

- `ingest.ack` 为帧接收状态。`coalesced` 代表此帧替换了一张尚未开始计算的旧帧。被替换的旧帧没有模型输出。
- `agent.response.delta` 为文字增量，`duplex.turn` 为最终决策。每个 `turn` 单独标识。`lane=watch` 的 `raw`、`ids` 和 `metrics` 适合核查原生行为。`duplex.speech`、`duplex.transcript`、`duplex.question` 对应语音活动、转写和确认后的问题。`duplex.audio` 为带 `rate` 的 Base64 PCM16LE。收到 `duplex.interrupt` 后客户端应立即清理待播放声音。
- `GET /api/v2/sessions/{session_id}/memories` 可查看当前在线记忆，也可用 `POST .../query` 直接提问。断开 WebSocket 或调用 `POST .../stop` 结束会话。独立本地服务还会回收创建后未连接且空闲超过 120 秒的会话。
- 本地服务默认写在 `src/backend/runtime/duplex`，可用 `--state` 改目录。在线图像、PCM、实时转写、文字增量和沉默帧只在内存里流转。平台会保留会话信息、控制事件、已提交问题及可见答复等文字。清空在线记忆不等同于删除平台历史。原始决策导出也可能包含用户内容，按私有数据保存。
