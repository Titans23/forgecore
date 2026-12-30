# ForgeCore 迁移与交付

本页供维护者使用。安装、离线对话、模型接入和会话示例见[项目首页](../README.md)。

## 组件边界

以下源码路径相对 [python/src/forge_core](../python/src/forge_core/)。

| 模块 | 维护职责 |
|---|---|
| `models/` | `client.py` 定义客户端，`api.py` 定义请求和计划，`routing.py` 与 `capabilities.py` 校验候选。DeepSeek 与 OpenAI 共用 Chat 流解析，各自处理参数和续传状态 |
| `events/` | `model.py` 与 `conversation.py` 定义模型和会话事件。`runtime.state` 仅保留兼容导入。工作区、审批和验证事实由宿主产生 |
| `runtime/` | `factory.py` 统一装配新建、恢复、分支、队列和工具选择。`TurnRunner` 执行唯一回合循环，发布终态前写入已配置的 Journal |
| `tools/` 与 `runtime/executor.py` | 工具目录校验和转交请求。宿主提供授权规则和能力映射。Hook 改写参数后重新校验及审批，调用租约在有序结算后释放 |
| `context/` | 默认不写工具原文或转录。设置私有 `artifact_dir` 后按摘要读取结果。压缩成功后从 `manager.messages` 获取新列表 |
| `sessions/` 与 `observability/` | 日志、队列和只读导出。观测区分逻辑调用与传输尝试，保留取消和未知用量，公开投影省略私有续传数据 |

内核不得导入 ForgeCode、下游应用、终端库或评测框架。仅模型适配器按需加载声明的传输依赖。`scripts/check_boundaries.py` 也扫描函数内部、类型检查分支和常见动态导入。宿主保有项目配置、文件与命令执行、领域校验、网络策略和资源清理职责。

## 事件与会话兼容

[事件契约](../contracts/events-v1.json)是唯一维护源。更新后在仓库根目录运行 `uv run --project python --no-sync python scripts/build_events.py` 生成包内资源，再执行[开发检查](../README.md#本地开发)。已有事件按原契约版本读取，界面和只读导出不重放工具。

Journal v2 的状态、写入头和工具去重来自同一有效分支。中性日志记录 `writer=forge-core` 和 `forge_core_version`。兼容宿主可通过 `writer_version` 注入旧版 `forge_version`，由 `DomainCodec` 编解码并重放领域任务，投影 `task_id`、`changed_paths` 和 `summary`。原始日志无需批量改写。

默认逻辑作用域为 `data_root/agents/<name>`。恢复时更换模型仍需显式分支。已打开的空闲会话可用 `await session.set_model(...)` 显式授权新客户端或模型计划。历史投影、图片与窗口检查通过后才写入 `model_selected`。前台子会话继承父回合工具范围、插件配置和截止时间。子调用用量归入父回合，借用的客户端由原所有者关闭。清理异常应核对 `cleanup_report`。

ATIF 和 OpenAI 导出只读有效日志链，保留写入方与导出器版本。可通过 `secrets` 提供额外脱敏值，原始日志和调试授权由宿主管理。

宿主通过 `AgentConfig` 共享配置解析。独立 SDK 仍用中立的 `AgentDefinition`。模型策略由宿主决定，`HarnessSession.open(model_plan=..., profiles=...)` 只使用显式授权的目标。传输默认值通过 `forge_core.models.PROVIDERS` 查询，不读取应用环境。URL 不能带查询串，迁移时将凭据放回专用配置字段。

只读消费者使用 `SessionStore.read_records`、`SessionStore.read_payload` 或 `sessions.trajectory.journal_events`。用 `request_accounting` 区分全角色记录、旧根会话记录与未知用量。Journal v2 格式不变。

## 迁入源码

1. 在[来源表](origins.csv)登记原仓库、完整提交、原文件路径与实际字节摘要、符号、目标、测试和许可。
   原文件有未提交修改时，留空 source_commit，在 working_tree_base 记录基准提交，
   working_tree_diff_sha256 记录相对基准的差异摘要或 untracked。source_sha256 始终指实际输入字节。
2. 公共行为测试只依赖本包。兼容旧调用者的对照由下游项目维护。
   更新 `scripts/wheel_contents.py` 中的精确清单及相应的归档测试。
3. 修改依赖后刷新 `python/uv.lock`。每个对外消费的新构建使用独立版本号，保留旧候选。

## 核对候选

完成[本地开发检查](../README.md#本地开发)后，从干净提交构建，清单与 wheel 放在同一独立目录。以下命令从仓库根运行。
`--build` 只写空目录，`--verify` 不会重新构建。

```sh
uv run --project python --no-sync python scripts/check_install.py --build dist/candidate
uv run --project python --no-sync python scripts/check_install.py --verify dist/candidate
```

清单包含发行名、版本、仓库、提交、文件名、SHA-256、Python、平台和 uv 版本。
CI 只在构建作业生成候选，单独传递摘要。Linux 和 Windows 下载同一份制品，
校验提交、归档范围、源码、许可和摘要。仓外新环境按锁定哈希安装第三方依赖，
再禁用索引安装本地 Core 并执行 `pip check`。
省略构建和验证参数时，脚本在 `dist/<提交号>/` 构建或复核。已有离线依赖时，给 `--verify` 追加 `--sha256 <独立取得的构建摘要> --deps <第三方 wheel 目录> --negative-checks`。

只检查可信构建。清单与文件一起下载时，单凭两者相符无法确认制品来源。

清单格式 1 记录事件契约版本和包内路径集合的 SHA-256。下游应独立核对来源、提交、wheel 摘要、RECORD 和清单，不信任文件自报的摘要。构建流程不会推送提交或发布包。下游切换时需一起固定来源提交、制品和依赖锁。
回退时恢复上一组匹配的应用代码、锁和原始 wheel，并在新环境复验。

<a id="context-sources"></a>

## 上下文来源

[来源表](origins.csv) 的原始摘要用于核对首次迁移。上游参考单独记录，不改变这些历史摘要。

- ForgeCode 的 `8a2dc4b` 采用了 [DeepSeek Harness 的工具结果裁剪策略](https://github.com/deepseek-ai/deepseek-harness/tree/f3803c96974ad4a94195fb97e5c637e9c2a3afe3/packages/compaction/compaction-tool-result-pruner)。`5162d4a` 将该实现迁入 ForgeCore。0.1.3 保持原有裁剪算法，随源码及 wheel 提供[上游许可](../python/LICENSE)。
- ForgeCode 的 `ee4d548` 参考了 [Pi 的预留与近期历史参数](https://github.com/earendil-works/pi/blob/e65b3b88c08412bb8ffbd21fb5dc5756064a6e5a/packages/coding-agent/src/core/compaction/compaction.ts#L126-L130)。`7fcf3c6` 将预留量调整为 49,152。切分、工具配对及摘要由本项目实现。

<a id="stream-sources"></a>

## 流式协议参考

Anthropic 参数增量的缓冲策略参考了 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness/blob/f3803c96974ad4a94195fb97e5c637e9c2a3afe3/packages/llm/llm-deepseek/src/translate.ts)。ForgeCore 自行处理事件、状态和错误，无运行时 DSH 或 Pi 依赖。
