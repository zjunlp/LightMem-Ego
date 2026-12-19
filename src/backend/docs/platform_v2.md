# LightMem-Ego v2 工作台

前端从 `GET /v2/capabilities` 获取可用的 Harness、模型、设备、传输和预设。选择 Harness 决定接收观察、处理记忆和回答问题的方式。模型 ID 决定实际访问的推理服务。工作台按已创建会话返回的能力显示采集、任务及记忆控件。

| Harness | 输入与回答 | 存储及边界 |
| --- | --- | --- |
| `em2mem_online` | 帧、音频、文字或 MP4 分块，使用 EM²Mem 的路由和证据问答 | 复用 M_cur、M_st、M_lt 文件、任务队列和问答历史。长期记忆需要后台处理 |
| `streamharness` | 由独立 Python 包处理观测、任务和主动决策 | 安装 `streamharness` 后自动注册。离线测试可选 `low_resource` |
| [`prostream_duplex`](../harnesses/prostream_duplex/README.md) | 本地 ProStream V4.3 step564 持续观测，允许随时语音或文字提问、打断和回看原始决策 | 私有部署显式启用，使用 `duplex_ws`、会话内视觉记忆和可选 CPU 语音。最后一个会话结束后释放模型 |
| `streamharness_auto` | 安装 StreamHarness 后，设置 `LIGHTMEM_AUTO_SIMULATION=1` 启用座舱模拟 | 复用 StreamHarness 能力，支持模拟信号与单路或多路视频回放。私有同名插件部署时关闭此开关 |
| `api_chat`（仅非公开部署显式开启 `LIGHTMEM_ENABLE_CHAT_API=1`） | 观察先进入有界队列，提问时发起一次图文 Chat Completions 流式请求 | 最近的文字和图像共用窗口，长度为 `min(max_images_per_call, 16)`。不存储原始媒体 |
| `api_stream` + `gemini_live` | 每个会话保持一条上游 WebSocket，实时发送 JPEG 和单声道 16 kHz PCM16 或对应 WAV，最近 16 条文字观测随下一个问题提交 | 显式提问结束当前输入轮次，返回模型语音的增量转写。等待回答期间暂停采集，暂不支持全双工打断、自动续连或音频播放 |

两个直连模式都没有记忆编辑和主动任务。平台仍会记录最终问答事件。原生 Live 使用 [Gemini Live 协议](https://ai.google.dev/api/live)，具体模型 ID 和服务可用性由接入方确定。

## 网页入口

- `/#/home` 介绍项目、研究成果和四个功能入口。
- `/#/scenarios` 用预设填充同一个 `/#/playground`，允许在创建前更换 Harness、模型和输入。模型服务由后端统一提供。创建会话可填写名称，进入工作台后或从「查看会话列表」可以改名，名称更新使用版本检查。新会话凭据和会话目录应由反向代理保护。
- `/#/devices` 提供 Rokid 客户端、采集指引和设备登记。登记配置与眼镜实际配对是两个步骤。右上角配置抽屉管理模型、帧率和分辨率。`/#/settings` 兼容链接会直接打开抽屉。
- `/#/memory` 将运行中会话与历史目录分别呈现。点击展开后才读取运行中的会话，可查看支持记忆的会话，按能力编辑和导出当前可见记录。停止后的记录仍由对应 Harness 的存储策略决定。
- `/#/collect` 为 EM²Mem 的采集和问答页。`/memories/` 展示已就绪的长期记忆目录，支持会话命名、图谱、记录、JSON 或 TXT 导入及单条记录 JSON 导出。编辑和回滚还需要管理员模式与可编辑的记忆版本。只有情景记忆时优先展示记录。
- `/history-demo/` 使用已绑定视频的会话，可回放、问答和编辑记忆。回答朗读依赖额外的 `/api/cabin-lab/tts` 服务。三页共用语言、明暗主题和字号偏好。
- 平台会话列表与长期记忆目录来源不同。使用独立存储时，平台会话不会自动同步到另一个服务的长期记忆目录。直连 API 会话没有长期记忆或图谱。

## 本地运行

在仓库根目录操作。按 [后端说明](../README.md) 准备 Python 环境、推理依赖和 ffmpeg。以下命令假设独立的 StreamHarness 仓库与本仓库同级，省略安装该包即可仅运行内置记忆和直连 API。

```bash
cd src/backend
python -m pip install -e ../../../StreamHarness
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

另开终端，在仓库根目录执行以下命令，访问 `http://localhost:5173/#/home`。Vite 默认将 `/api` 转发到本机 8000 端口，其他后端地址使用 `LIGHTMEM_BACKEND_URL`。

```bash
cd src/clients/web
npm ci
npm run dev
```

- 在服务启动前设置 `OPENAI_BASE_URL`（含版本路径，例如 `https://www.dmxapi.cn/v1`）及可选的 `OPENAI_API_KEY`。Gemini Live 使用独立的 `GEMINI_API_KEY` 和可选的 `GEMINI_LIVE_URL`，后者为完整的双向 WebSocket 地址。两套密钥分开使用。
- 仅受保护的开发接口支持会话级 `api_key`。网页不再提供凭据或地址输入。仅在可信 HTTPS 后端使用。密钥不进入会话快照，不下发给独立 Worker。OpenAI 兼容请求如需覆盖 `base_url`，须自带密钥，且目标须完整匹配服务端 `LIGHTMEM_API_ENDPOINTS` 的逗号分隔 HTTPS 列表。Live 仅用服务端指定的端点。
- 在默认存储路径下，完整 EM²Mem 处理另需在 `src/backend` 运行 `bash scripts/start_online_all_workers.sh`，按后端说明配置独立的模型、向量、ASR 和 Worker 环境。仅验证即时帧和文字问答时，可禁用 `EM2MEM_AUDIO_ASR_ENABLED` 和 `EM2MEM_FRAME_STREAM_ENQUEUE_REFINE`，并单独启动 `python -m harnesses.em2mem_online.workers.stream_worker` 处理分块和收尾。
- 默认 SQLite 位于 `runtime/platform_state.sqlite3`，可用 `LIGHTMEM_PLATFORM_DB` 覆盖。修改 `LIGHTMEM_MEDIA_ROOT` 后，EM²Mem Worker 的 `--sessions-root` 须指向同一目录，`--project-root` 指向其父目录，任务位于同级 `online_tasks`。停止会话会释放运行实例。删除会话索引和事件后，原始 EM²Mem 文件仍按旧系统的保留策略管理。

## 公开体验

网页构建时设置 `VITE_PUBLIC_PLAYGROUND=1`，后端启动时设置 `LIGHTMEM_PUBLIC_PLAYGROUND=1`。反向代理只转发 `/api/play/v2/sessions` 及其子路径至 `/play/v2/sessions`，保留 `/api/v2/sessions` 和设备登记的访问控制。参见 [HTTPS 部署说明](../../clients/web/deploy/README.md)。

首次提问或记录观测时按需创建会话。演示视频附带双语场景说明，提问时发送说明和当前画面。连续采样需要手动开启。座舱模拟可单独加载驾驶员、舱内或前视录像，按最短视频的长度同步回放。提问时发送每路当前帧和模拟信号，切换场景、确认或拒绝建议会写入文字观测。模拟不连接车辆。已安装的私有车载组件只在对应部署中注册。

访客通过同站安全 Cookie 访问自己的会话，每个浏览器最多 3 个运行会话，单进程最多 24 个，空闲 30 分钟后停止。关闭运行实例不会清除持久化媒体。访客路径拒绝私有 Harness、设备绑定、自定义密钥和上游地址。管理员模式保留编辑入口控制，历史目录沿用原服务自身的权限和存储策略。

公开服务在后端配置 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，由部署方承担推理费用。访客的文字和画面会发送给托管模型。单个浏览器每分钟最多 12 次提问或主动检查、330 次观测，单进程合计上限分别为 60 和 1200。部署时另在供应商处配置预算。

`LIGHTMEM_HOSTED_MODELS` 以逗号分隔允许的模型 ID。公开部署的默认范围由 `services/visitor_sessions.py` 定义。每个 Harness 的 `metadata.model_ids` 由后端下发，访客创建会话时再次校验。模型还需满足协议兼容性和服务端凭据要求。

| 公开入口 | 默认模型 | 其他可选模型 |
| --- | --- | --- |
| EM²Mem Online | GPT-4o Mini | GPT-4.1 Mini、Qwen3-VL Plus、Qwen3.5 27B、Qwen3.5 Flash、GLM-4.6V、本地 Qwen3-VL-8B-Instruct |
| StreamHarness / Auto 模拟 | Qwen3-VL Plus | Qwen3.5 27B、Qwen3.5 Flash、GLM-4.6V、本地 Qwen3-VL-8B-Instruct |
| ProStream Duplex | ProStream V4.3 · step564 | 托管端指定本地底座、LoRA 导出目录和单卡设备 |
| Streaming API | Gemini 3.1 Flash Live | Gemini 3.8 Live、Gemini 4 Live |

StreamHarness 在本地的运行会话中写入并检索记忆。使用托管模型时，观测和检索结果可随推理请求发送给提供商。模型侧跨请求复用 KV 缓存取决于上游。选择本地 Qwen 后，只有配置独立的 `EM2MEM_LOCAL_LLM_BASE_URL` 才能运行，平台不会启动推理进程。

Gemini Live 由 `harnesses/api_stream/gemini.py` 接入。服务端通过 `GEMINI_API_KEY` 授权，需要出站代理时配置 `GEMINI_LIVE_PROXY`。前端只显示原生流式输入模型，文字提问触发一轮回答。MiniCPM、OneStreamer 目前是计划项。

## 最小请求

以下示例在配置了服务端密钥的本地实例上运行。将 `direct_api` 改为 `ego_memory` 即可向 EM²Mem 发相同的观察和问题。离线测试可将创建请求改成 `{"harness_id":"em2mem_online","model_id":"mock-vlm"}`。

```bash
api=http://127.0.0.1:8000/v2
sid=$(curl -fsS "$api/sessions" -H 'Content-Type: application/json' \
  -d '{"profile_id":"direct_api"}' | python -c 'import json,sys; print(json.load(sys.stdin)["session"]["session_id"])')
curl -fsS "$api/sessions/$sid/text" -H 'Content-Type: application/json' \
  -d '{"sequence_id":1,"text":"门卡在桌上的蓝盒子里。"}'
curl -fsS "$api/sessions/$sid/query" -H 'Content-Type: application/json' \
  -d '{"question":"门卡在哪里？","include_evidence":true}'
curl -fsS -X POST "$api/sessions/$sid/stop"
```

下列路径均相对于 `/v2/sessions/{session_id}`。

- `POST /observations` 接收统一 JSON。也可以用 `/frames`、`/audio`、`/chunks` 的 multipart 字段 `frame`、`audio`、`video`。同一来源和流的序号应递增。使用 `video_chunks` 时从 0 连续上传。429 表示当前有背压，等待后重试。
- 提问前订阅 `GET /events/stream` 或连接 `/ws`。直连模型的 `agent.response.delta` 只实时发送，最终 `agent.response` 可由 `/events` 读取。断线后以前端收到的最终回答为准。
- 活跃会话可通过 `GET /memories?tier=M_cur`、`M_st` 或 `M_lt` 查看对应层。短期记录通过 `PUT` 和 `DELETE /memories/{memory_id}` 修改。长期图谱使用 `GET /memories/graph`，版本化编辑和回滚使用 `PUT /memories/30sec` 与 `POST /memories/30sec/rollback`，沿用原请求体和 `Idempotency-Key`。
- `GET /stream/metrics` 查看接入结果和运行时状态。帧问答的 `metadata` 包含检索模式、发给模型的图片数量及候选证据帧。候选帧可能多于实际发送的帧。

## 扩展与部署

1. 对已支持的提供方，在 [模型配置](../../../configs/models/default_models.yaml) 增加模型、能力、凭据环境变量和可选的 `revision`，在 [profiles](../../../configs/profiles) 增加常用组合后重启。新增上游协议时在 `harnesses/api_stream` 实现连接、观察、流式回答及释放，再注册提供方。
2. 新算法实现 [Harness](../contracts/harness.py)，通过下述插件入口注册工厂和能力。可选的记忆及任务能力由独立协议描述。设备和传输只需归一化为 Observation。避免在路由层加入模型逻辑。
3. `harnesses/em2mem_online` 持有记忆、检索、视觉、分段及预处理实现。Worker 使用 `python -m harnesses.em2mem_online.workers.<模块名>`，工具使用 `python -m scripts.<模块名>`。原协议的路由和服务分别集中到 `api/em2mem`、`services/em2mem`。旧 `/stream`、Rokid、RTMP、WHIP 和历史视频流程继续使用原接口。
4. 活跃会话、模型连接和事件订阅驻留在单个 API 进程内。重启后需重建会话。生产环境须在反向代理做访问控制，启用 HTTPS、WebSocket Upgrade、SSE 禁用缓冲。共享管理员入口没有用户级数据隔离。
5. 在 `src/clients/web` 运行 `npm run build`，将同一次构建的首页、记忆页、视频页和静态资源一并发布到网站根目录。旧的 `/platform/` 链接重定向到首页。分开部署后端时，将 `/api/v2/` 反代到平台服务的 `/v2/`，其他 `/api/` 流量转发到保留历史数据的服务。公开首页仅需放行平台的 `health`、`capabilities` 和 `models/check` 三个接口。静态部署见 [客户端说明](../../clients/web/deploy/README.md)。

回归命令为后端目录下的 `python -m pytest -q tests ../../tests`，以及 Web 目录下的 `npm test`、`npm run test:history` 和 `npm run test:browser`。完整回归需安装 StreamHarness、pytest、jsonschema、Chromium 和 ffmpeg。

### 独立包与私有部署

EM²Mem Online 的实现随本仓库发布。StreamHarness 通过 pip 安装，由本仓库适配器对接。Gemini Live 使用 WebSocket 客户端，OpenAI 兼容 API 使用 HTTP 客户端，两者共用会话和事件逻辑。外部算法包可以在自身的 `pyproject.toml` 声明入口。

```toml
[project.entry-points."lightmem_ego.harnesses"]
streamharness_auto = "streamharness_auto.integration:registration"
```

`registration()` 返回二元组 `(HarnessCapabilities, factory)`，其中能力对象的 `id` 必须等于入口名称。`factory(config)` 接收服务端组装的会话配置并返回 Harness。服务端只加载 `LIGHTMEM_HARNESS_PLUGINS` 中明确列出的入口，多个名称用逗号分隔。缺失、重复、冒用内置名称或能力声明不匹配都会阻止该实例启动。公开服务保持此变量为空，创建会话和预设列表都以服务端注册表为准。

私有服务单独使用受保护的域名或网关、数据库和媒体目录。启用入口的范围是整个服务实例。若要在同一实例内按用户授权，还需要额外的身份认证和权限策略。不要把私有实例的能力接口或历史记录暴露给公开站点。

前端私有构建将相应组件和 `manifest.js` 或 `manifest.ts` 放进 `src/clients/web/src/harness_plugins/<id>/`。例如下面的清单使用私有包提供的组件和配置，公开构建不包含它们。

```js
export default {
  id: 'streamharness_auto',
  inputs: { http_frame_audio: { zh: '多路视频重放', en: 'Multi-camera replay' } },
  scenarios: [{
    profile: 'automotive',
    title: { zh: '车载', en: 'Automotive' },
    body: { zh: '回放车载多路视频', en: 'Replay synchronized camera feeds' }
  }],
  InputPanel: MultiCameraPanel,
  panels: [
    { id: 'habits', capability: 'habit_learning', Component: HabitPanel },
    { id: 'audit', capability: 'action_audit', Component: ActionAuditPanel }
  ]
}
```

场景的 `profile` 对应私有部署的 `configs/profiles/automotive.yaml`，其中 `harness` 与清单 ID 一致。输入组件接收 `session` 和 `onError`，可以通过现有帧接口按不同 `streamId` 送入多路视频。附加面板还接收 `events` 和 `memories`。声明了 `capability` 的面板只在会话返回的 `capabilities.metadata.features` 包含该能力时渲染。前端只加载构建时打包的组件，不执行后端返回的脚本。

### 通过 SSH 转发本地 API

当 Nginx 和 API 位于不同机器时，可在 API 主机运行 `bash scripts/platform_tunnel.sh 用户名@云端主机 私钥路径 18091`。第三个参数为本地监听端口。需要代理时，将 `LIGHTMEM_TUNNEL_HTTP_PROXY` 设为本机 HTTP CONNECT 代理的回环地址和端口。脚本在每次连接时检查监听端口，如果代理未运行就直接连接。云端需允许 Unix 套接字转发，预先建立目录 `/var/lib/nginx/lightmem-v2`，属主为部署用户，属组为 Nginx 工作进程的组，权限为 `2750`。

将 Nginx 的平台代理目标设为 `proxy_pass http://unix:/var/lib/nginx/lightmem-v2/api.sock:/v2/;`，同时保留访问控制、SSE 和 WebSocket 配置。每次连接都建立独立套接字，远端健康检查通过后原子更新 `api.sock`。旧连接未释放时，新连接仍能接管流量。建议使用进程管理器设置 `Restart=always` 和 `RestartSec=3`。重连不会恢复已经中断的上游模型会话。

分别检查 API 主机的 `/v2/health` 和站点的 `/api/v2/health`。仅有本地健康检查成功时，应检查转发服务、远端套接字权限及 Nginx 日志。
