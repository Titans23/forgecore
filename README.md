# ForgeCore

ForgeCore 是独立的 Python 发行包，发行名为 `forge-core`，导入名为 `forge_core`。
当前版本提供消息、工具结果、运行时事件类型、事件校验、观测上下文、用量计价和脱敏。
支持会话日志、消息队列、分支、故障恢复和只读导出。工具目录、授权规则、可信插件、模型流观察和历史压缩可单独使用。
独立入口 `forge_core.api.HarnessSession` 与 ForgeCode 共用会话生命周期及回合循环。
宿主决定哪些模型和凭据可以使用，提供原生执行与编程功能。Core 负责通用模型调用、流式传输与计量。

## 模型和事件

基础包不依赖模型 SDK。按需安装 `forge-core[openai]` 使用 Chat Completions、Responses 或 DeepSeek，
`forge-core[anthropic]` 使用 Messages，`forge-core[gemini]` 使用 REST。
用 `forge_core.models.ProviderConfig` 显式传入端点、模型和凭据，交给
`HarnessSession.open(options, provider_config=config)`。显式传入的 `model_client_factory` 优先。
宿主负责解析密钥，Core 不查找项目配置文件。

统一入口 `forge_core.models.create_model_client(config)` 和 `provider_config` 会话都返回或持有 `ModelGateway`。显式注入的工厂仍由宿主控制。注册表的 `create` 仅用于构造底层传输，默认网关按授权绑定，传输自身的重试次数为零。

策略把 `ModelRequest` 转换为 `ModelPlan`。宿主按 `ModelTarget` 提供授权的 `Binding`，
由 `ModelGateway(plan, grants, limiter=...)` 实现同一个流接口。可复用同一事件循环内的
`RequestLimiter` 限制并发和每秒请求数。默认没有备用模型。只有显式允许的失败原因可触发切换。
跨模型请求不转交私有续传数据。参考 [独立安装探针](scripts/installed_probe.py) 的非编程策略。

`forge_core.events` 导出原有模型与会话事件、`event_dict` 和持久事件校验。
流式工具参数只能在收到有效工具终止事件后执行。自定义模型发完工具调用后需发
`ModelResponseCompleted("tool_use")`。一次响应结束后仍可能继续请求模型，完整回合以
`TurnCompleted` 结束。

## 离线对话

安装本地 wheel 后，注入一个同步工厂。客户端的 `stream` 直接返回异步迭代器。

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from forge_core.api import HarnessSession, SessionOptions
from forge_core.runtime.state import ModelTextDelta, ModelResponseCompleted

class Demo:
    async def stream(self, messages, tools=None, system=None):
        yield ModelTextDelta("你好")
        yield ModelResponseCompleted("end_turn")

async def main():
    with TemporaryDirectory() as tmp:
        options = SessionOptions(data_root=Path(tmp))
        async with await HarnessSession.open(options, model_client_factory=Demo) as session:
            print((await session.run("hello")).text)

asyncio.run(main())
```

使用固定的私有目录和同名 Agent 时，向 `open` 传入 `resume_identifier=session_id` 即可恢复。
每个会话同一时间只运行一个回合。提前停止消费请用 `contextlib.aclosing(session.stream(...))`。
只加载明确受信任的插件。SDK 默认仅为这些插件映射只读能力，插件回调在宿主进程中运行。

## 会话

显式传入逻辑范围和独立的私有数据目录。以下代码使用临时目录，不读取用户会话。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from forge_core.sessions.store import SessionStore

with TemporaryDirectory() as tmp:
    store = SessionStore(Path(tmp) / "scope", data_root=Path(tmp) / "private")
    journal = store.create(model="offline")
    journal.record_user_message({"role": "user", "content": "你好"}, None)
    state, writer = store.open(journal.session_id)
    assert state.info.sequence == writer.sequence
```

遇到未知领域任务时，`state.unsupported_tasks` 保留原载荷，`writer.read_only_reason` 说明拒绝续写的原因。
旧版中性会话须显式 fork。写入结果不确定时关闭旧写入器，重新打开核对，不能自动重放工具。

## 本地开发

在仓库根目录使用 Python 3.12 或更新版本以及 uv。虚拟环境位于 `python/.venv`。

```sh
uv sync --project python --locked --group dev
uv run --project python --no-sync python scripts/build_events.py --check
uv run --project python --no-sync python -I -B -m pytest -q python/tests
uv run --project python --no-sync python scripts/check_boundaries.py
uv run --project python --no-sync python scripts/check_install.py
```

最后一条命令要求工作树干净。首次执行时在 `dist/<提交号>/` 构建 wheel 与清单，
后续执行复核原文件并在全新的仓外虚拟环境安装。
已有第三方 wheel 目录时可使用 `--verify <候选目录> --sha256 <构建摘要> --deps <依赖目录> --negative-checks`。
缺省时先按锁定哈希下载依赖，再断开索引安装。检查包括逐项 RECORD、独立聊天、插件计算、重开、轨迹、提前关闭和取消。单独构建和跨平台复核见[迁移说明](docs/migration.md)。
请勿将虚拟环境、构建产物、凭据或会话数据提交到版本库。

## 许可和来源

根目录与 Python 发行包保留原始 MIT 许可和版权声明。工具结果裁剪的[第三方许可](python/THIRD_PARTY_NOTICES.md)随 wheel 分发。
[来源表](docs/origins.csv) 按批次记录原仓库、完整提交、
文件路径与 SHA-256、符号、目标路径、验证用例和许可。未提交的差异需要单独记录。
