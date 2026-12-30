# ForgeCore 的迁移边界

共享类型与事件校验由本包提供，调用者通过固定版本的 wheel 使用它们。
事件只在 `contracts/events-v1.json` 维护。运行 `uv run --project python --no-sync python scripts/build_events.py`
更新包内资源，提交前用 `--check` 核对。应用自行维护 RPC、数据库、执行策略和网络发送。

Journal 沿用 v2，状态、写入头和工具去重都来自同一有效分支。中性写入记录
`writer=forge-core` 和 `forge_core_version`，兼容宿主可通过 `writer_version` 注入旧版 `forge_version`。
领域任务由宿主的 `DomainCodec` 编解码并重放。宿主可提供 `task_id`、`changed_paths` 和 `summary`
投影历史信息。原始日志无需批量改写。
内核不得导入 ForgeCode、评测框架、下游应用或终端库。只有 models/providers 的三个可选适配器可导入各自声明的传输库。
基础依赖、可选依赖及 wheel 文件表分开校验。模型事件在 `events/model.py`、会话事件在 `events/conversation.py` 定义。`events` 提供公共投影，`runtime.state` 只保留兼容导入。
`models/client.py` 定义客户端，`models/api.py` 定义策略请求和计划，`models/routing.py` 结合 `models/capabilities.py` 校验候选。DeepSeek 的推理续传和参数差异独立，Chat 流解析与 OpenAI 共用。
应用产生工作区、验证和审批事实。观测器按逻辑调用与实际尝试分别记录，包含失败和取消，公开投影省略私有续传数据。
新旧入口使用相同事件类型。已持久化事件仍按原契约版本读取，界面和导出不触发重放执行。
`scripts/check_boundaries.py` 遍历包内所有 Python 文件，包括函数和类型检查分支。
它识别普通导入和常见动态导入，不能静态确定的动态模块名需要先改为显式导入。
此检查不能替代对运行时代码的审查。

## SDK 与装配

`SessionOptions` 要求私有数据目录，默认 Agent 为 `core`。逻辑作用域为 `data_root/agents/<name>`，
实际日志沿用按作用域计算的项目键。宿主提供模型工厂、显式模型选择和跨供应商历史转换。
`runtime.factory` 统一创建、恢复、分支、待处理输入和工具选择。模型覆盖需要显式分支。
前台子会话继承父回合有效工具、插件配置及调用者期限。子调用用量归入父回合，借用的模型由原所有者关闭。
`cancel()` 同步发出取消请求，`close()` 异步等待清理。检查返回的清理状态和异常上的 `cleanup_report`。

## 组件边界

工具目录只校验和转交调用。宿主负责审批和可信能力映射，插件回调在宿主进程中执行。
`ToolExecutor` 根据注册效果选择处理器。默认仅提供只读处理器，未配置授权时拒绝调用。
Hook 修改参数后重新校验和审批。租约由一次调用持有，完成观察和有序结算后释放。
普通策略不接触工作区，未验证的结果保留 unverified。编程策略负责工作区锁、范围、证据、作业和验收。
`Conversation.stream` 使用唯一的 `TurnRunner`，发布终态前写入已配置的 Journal。
调用者须在退出时等待 `runtime_close()`。提前停止消费时通过 `contextlib.aclosing` 关闭流。
`ObservedModelClient` 按实际请求计数，保留未确认用量和不完整响应，不重发已产生语义输出的请求。
`ContextManager` 默认不写转录或工具结果。提供私有 `artifact_dir` 后可按摘要读取大结果。
压缩成功后通过 `manager.messages` 取得新列表。宿主可注入摘要模板、仓库上下文和证据筛选器。
`sessions.trajectory` 的 OpenAI 和 ATIF 导出只读有效日志链，保留原始写入方和独立的导出器版本。
导出前应通过 `secrets` 传入需额外遮盖的敏感值。原始日志及调试授权由宿主管理。

## 迁入源码

1. 在[来源表](origins.csv)登记原仓库、完整提交、原文件路径与实际字节摘要、符号、目标、测试和许可。
   原文件有未提交修改时，留空 source_commit，在 working_tree_base 记录基准提交，
   working_tree_diff_sha256 记录相对基准的差异摘要或 untracked。source_sha256 始终指实际输入字节。
2. 公共行为测试只依赖本包。兼容旧调用者的对照由下游项目维护。
   更新 `scripts/wheel_contents.py` 中的精确清单及相应的归档测试。
3. 修改依赖后刷新 `python/uv.lock`。每个对外消费的新构建使用独立版本号，保留旧候选。

## 核对候选

从干净提交构建，清单与 wheel 放在同一独立目录。以下命令从仓库根运行。
`--build` 只写空目录，`--verify` 不会重新构建。

```sh
uv run --project python --no-sync python scripts/check_install.py --build dist/candidate
uv run --project python --no-sync python scripts/check_install.py --verify dist/candidate
```

清单包含发行名、版本、仓库、提交、文件名、SHA-256、Python、平台和 uv 版本。
CI 只在构建作业生成候选，单独传递摘要。Linux 和 Windows 下载同一份制品，
校验提交、归档范围、源码、许可和摘要。仓外新环境按锁定哈希安装第三方依赖，
再禁用索引安装本地 Core 并执行 `pip check`。
只检查可信构建。清单与文件一起下载时，单凭两者相符无法确认制品来源。

构建流程不会推送提交或发布包。下游切换时需一起固定来源提交、制品和依赖锁。
回退时恢复上一组匹配的应用代码、锁和原始 wheel，并在新环境复验。

<a id="context-sources"></a>

## 上下文来源

[来源表](origins.csv) 的原始摘要用于核对首次迁移。上游参考单独记录，不改变这些历史摘要。

- ForgeCode 的 `8a2dc4b` 采用了 [DeepSeek Harness 的工具结果裁剪策略](https://github.com/deepseek-ai/deepseek-harness/tree/f3803c96974ad4a94195fb97e5c637e9c2a3afe3/packages/compaction/compaction-tool-result-pruner)。`5162d4a` 将该实现迁入 ForgeCore。0.1.3 保持原有裁剪算法，随源码及 wheel 提供[上游许可](../python/THIRD_PARTY_NOTICES.md)。
- ForgeCode 的 `ee4d548` 参考了 [Pi 的预留与近期历史参数](https://github.com/earendil-works/pi/blob/e65b3b88c08412bb8ffbd21fb5dc5756064a6e5a/packages/coding-agent/src/core/compaction/compaction.ts#L126-L130)。`7fcf3c6` 将预留量调整为 49,152。切分、工具配对及摘要由本项目实现。

<a id="stream-sources"></a>

## 流式协议参考

Anthropic 参数增量的缓冲策略参考了 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness/blob/f3803c96974ad4a94195fb97e5c637e9c2a3afe3/packages/llm/llm-deepseek/src/translate.ts)。ForgeCore 自行处理事件、状态和错误，无运行时 DSH 或 Pi 依赖。
