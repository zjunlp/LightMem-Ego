# 记忆系统的性能与扩展

在同一台机器上，对优化前暂存区快照和当前工作区分别运行了 [离线基准](../scripts/benchmark_memory.py)。初始归档 5,000 条、活跃窗口 1,000 条时，运行时写入一条文字观测的中位数从 520.788 ms 降到 12.199 ms。主要收益来自减少历史文件读写、重复序列化、全文分词和候选项复制。使用真实模型时，推理、网络和排队仍需单独测量。

实际视频的解码、语音转录、记忆构建与检索问答数据见[真实视频评测](video_performance.md)。

## 复现

在仓库根目录使用已安装后端依赖的 Python 环境运行以下命令。脚本创建临时会话，使用合成内容，无需模型服务、外部密钥或 GPU。两侧应使用相同文件系统、同一个脚本和相同环境变量。对照其他代码快照时将 PYTHONPATH 的两个目录改为该快照下的路径。

```bash
export PYTHONPATH=src/backend:src/backend/src
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
python src/backend/scripts/benchmark_memory.py --audit
for run in 1 2 3; do
  for size in 1000 5000; do
    python src/backend/scripts/benchmark_memory.py --size "$size" --repeats 9 --temp-root .
  done
done
```

[逐轮结果及基线 Git tree](benchmarks/memory_20261216.json)记录了 12 次独立进程的结果。下表单位均为毫秒。每个进程取 9 次操作的中位数，首次检索与从空索引构建各执行 1 次，然后对三个进程的结果再取中位数。初始规模指追加前的归档量，测试期间还会写入 9 条新记录。两种规模的活跃窗口都限制在 1,000 条。

| 操作 | 1,000 条优化前 | 1,000 条优化后 | 5,000 条优化前 | 5,000 条优化后 |
| --- | ---: | ---: | ---: | ---: |
| 顺序追加单事件 | 160.178 | 10.298 | 487.075 | 7.473 |
| 读取最近 8 条 | 32.601 | 0.183 | 32.043 | 0.124 |
| 提交内容未变的更新 | 159.069 | 1.161 | 452.522 | 2.671 |
| 首次文本检索 | 795.854 | 119.240 | 596.262 | 100.054 |
| 同一检索器重复提问 | 21.452 | 5.852 | 16.205 | 3.783 |
| 每次新建检索器 | 91.368 | 5.887 | 65.783 | 4.022 |
| 构建活跃窗口向量索引 | 6877.507 | 137.539 | 6735.604 | 98.546 |
| 复查未变的向量索引 | 35.865 | 3.710 | 36.254 | 2.728 |
| 向量打分 | 12.247 | 4.186 | 12.550 | 3.019 |
| 当前记忆写入文字 | 1.865 | 1.115 | 1.566 | 0.869 |
| 运行时接收文字观测 | 158.399 | 11.589 | 520.788 | 12.199 |
| 运行时模拟问答 | 37.756 | 0.579 | 39.073 | 0.668 |

- 首次检索包含延迟导入。热检索使用相同问题，仍重新打分。共享主机负载和文件系统缓存会影响数值。5,000 条的热检索三次进程中位数为 5.878、3.700 和 3.783 ms，不能据此推断归档越大越快。
- 定时用的向量编码器返回 128 维常量，刻意隔离索引和磁盘开销。常量向量容易压缩。模拟问答包含线程调度、最近证据读取和 QA 历史写入，不经过真实 LLM、视频解码或长时图谱构建。
- 定时脚本同时对五组中英文查询的事件 ID、顺序与分数计算指纹。两个规模的前后结果分别为 `7b119a47fa4ba92f` 和 `89d32bb67380b916`。
- 单独运行 `--audit` 可核对 360 组查询。它组合 10 个问题、活跃或归档数据、三种上下文、三种返回数量，以及纯文本或模拟稠密分数。两侧指纹均为 `e2d5e5c1a381c0c8`。这些检查只验证样本上的行为一致性，实际问答质量仍需标注数据评估。

## 按需求修改代码

| 需求 | 入口及约束 |
| --- | --- |
| 修改存储、接入限制、跨域和公开配额 | [app.yaml](../../../configs/app.yaml) 由 [settings.py](../settings.py) 解析。[PlaygroundPolicy](../playground_policy.py) 统一处理公开列表和配额。公开模式仅允许模拟座舱，私有插件仍受后端限制。 |
| 添加模型或切换默认值 | 在 [models](../../../configs/models/) 描述模型与环境变量名，在 [harnesses](../../../configs/harnesses/) 设置默认模型和运行参数。会话明确传入的值优先于指定的 profile，再使用对应 Harness 默认值。公开部署可用 `LIGHTMEM_HOSTED_MODELS` 覆盖托管列表。 |
| 添加外部 Harness | 在独立包的 `lightmem_ego.harnesses` entry point 返回能力描述和工厂，通过 `LIGHTMEM_HARNESS_PLUGINS` 启用。内置适配器由 [builtins.py](../registries/builtins.py) 装配。能力来自适配器，YAML 负责显示信息与默认参数。 |
| 修改角色对应的模型 | [model_policy.py](../harnesses/em2mem_online/model_policy.py) 管理旧环境变量的优先级。[config_values.py](../config_values.py) 处理类型和别名。查询使用会话的只读凭据，后台工作进程使用部署配置。 |
| 调整问答流程 | [query](../harnesses/em2mem_online/query/) 下的 question_intent 判断意图，query_time 处理时钟，session_state 读取版本，memory_completeness 评估证据，answer_prompts 构造提示词，generation 处理重试和流，stream_answer 标注流式证据，timing 记录耗时。query_engine 负责编排和长期引擎。 |
| 改工作台的数据加载 | [catalog.js](../../clients/web/src/pages/playground/catalog.js) 选择模型和输入源。[usePanelData.js](../../clients/web/src/pages/playground/usePanelData.js) 按可见面板读取数据，切换时取消请求，对密集通知合并刷新。 |

## 存储和缓存约束

[短期记忆](../harnesses/em2mem_online/memory/short_term/) 继续使用原有 JSONL 和状态文件。写入方应通过 MSTStore 获取会话锁。只有本进程已建立完整 ID 集、文件未被其他进程替换且新 ID 严格有序时，单条归档才会追加并同步到磁盘。重启后首次写入、乱序、重复 ID、批量写入和限长归档走合并与原子替换。活跃文件、归档、状态文件分别发布，跨文件没有事务保证。归档失败时检查 `pending_archive_event_ids` 和 `archive_error`，按原 ID 重试。

快照以文件设备、inode、纳秒级修改与状态变更时间及文件大小识别版本。完整快照复用词法索引，时间子集重新统计。外部读取返回独立副本。活动窗口写入和乱序合并仍随数据量增长。会话内的短期回答客户端和长期查询引擎在停止时释放。长时间运行的进程还需关注向量文件保留的历史版本数。

| 环境变量 | 默认值 | 调整依据 |
| --- | ---: | --- |
| EM2MEM_MST_CACHE_BYTES | 33554432 | 每进程最多 64 个 JSONL 快照，按文件字节计费。设为 0 关闭共享文件快照。解码对象、词法特征、归档 ID 集和向量另占内存。 |
| EM2MEM_MST_INDEX_CACHE_SESSIONS | 8 | 每进程保留的向量索引实例上限，最小为 1。 |
| EM2MEM_MST_EMBED_BATCH_SIZE | 2 | 每次调用编码器的文档数，按模型显存、接口上限调整。 |
| EM2MEM_MST_INDEX_CHECKPOINT | 128 | 首批立即发布，此后每新增至少该数量的向量发布一次，结束时发布余量。异常退出后重新计算未发布部分。 |

验证线上收益时，按会话长度分别观察写入和问答的 P50、P95、峰值常驻内存、队列等待、检索、模型首字与完整回答耗时。对照相同模型、输入帧率、问题集及并发度，并检查时间覆盖和证据召回。
