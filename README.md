# ForgeCore

ForgeCore 是可独立使用的 Python Agent 运行时。发行名为 `forge-core`，导入名为 `forge_core`。它负责会话、模型与工具循环、事件、上下文压缩、用量和取消。宿主选择模型、提供凭据并授权工具。需要终端、代码仓库和文件权限时，可使用 [ForgeCode](https://github.com/Titans23/forgecode)。

## 安装

在 ForgeCore 仓库根目录使用 Python 3.12+ 和 uv。

```sh
uv sync --project python --locked --no-dev
uv run --project python --no-sync python -c "import forge_core; print(forge_core.__version__)"
```

已有可信 wheel 时，也可以在独立虚拟环境中用 `uv pip install /path/to/forge_core-0.1.4-py3-none-any.whl` 安装。下游若固定了摘要，须使用与锁匹配的原始文件。源码版本、wheel 和 GitHub Release 是不同的交付状态。

## 离线对话

将下例交给安装了 ForgeCore 的解释器执行。源码环境使用 `uv run --project python --no-sync python`。示例注入本地客户端，使用临时目录，不需要模型 SDK、密钥或工作区。

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from forge_core.api import HarnessSession, SessionOptions
from forge_core.events.model import ModelTextDelta, ModelResponseCompleted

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

`run` 等待完整结果，`stream` 逐个返回事件。每个会话同时只运行一个回合。提前停止消费时用 `contextlib.aclosing(session.stream(...))` 关闭流。`cancel()` 发出取消请求，`await session.close()` 等待清理。插件在宿主进程执行，只加载受信任的代码。

## 模型和事件

| 需求 | 入口 |
|---|---|
| 使用默认网关 | 构造 `forge_core.models.ProviderConfig`，调用 `HarnessSession.open(options, provider_config=config)` |
| 注入客户端 | 传入同步 `model_client_factory`，客户端的 `stream` 返回异步迭代器。两种入口同时给出时优先使用工厂 |
| 自定义策略 | 把 `ModelRequest` 转成 `ModelPlan`，为 `ModelTarget` 绑定授权的 `Binding`，通过 `ModelGateway` 执行。参见[安装探针](scripts/installed_probe.py) |
| 订阅工具和回合事件 | 从 `forge_core.events` 导入公开类型、`event_dict` 和校验接口。工具响应结束时发送 `ModelResponseCompleted("tool_use")`，回合结束才发送 `TurnCompleted` |

源码环境在同步命令后添加 `--extra openai`、`--extra anthropic` 或 `--extra gemini`。OpenAI 选项包含 Chat Completions、Responses 和 DeepSeek。宿主自行解析密钥，Core 不搜索项目配置文件。

默认网关通过注册表创建底层传输。重试由网关控制，传输 SDK 内部重试关闭。同一事件循环内可共享 `RequestLimiter` 控制并发和请求速率。默认没有备用模型，切换需要显式授权，私有续传数据不跨模型传递。

## 会话

使用固定的私有 `data_root` 和同名 Agent，向 `open` 传入 `resume_identifier=session_id` 恢复已有会话。需要直接检查日志时，可使用底层存储接口。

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

未知领域任务保留在 `state.unsupported_tasks`。拒绝续写的原因见 `writer.read_only_reason`。旧版中性会话须显式分支。写入结果不确定时关闭旧写入器并重新打开核对，避免重复执行工具。

## 本地开发

```sh
uv sync --project python --locked --group dev
uv run --project python --no-sync python scripts/build_events.py --check
uv run --project python --no-sync python -I -B -m pytest -q python/tests
uv run --project python --no-sync python scripts/check_boundaries.py
```

组件归属、契约维护、候选构建和跨平台验证见[迁移与交付](docs/migration.md)。

## 许可和来源

[项目许可](LICENSE)与 [Python 发行许可](python/LICENSE)内容一致，包含工具结果裁剪的第三方许可。[来源表](docs/origins.csv)记录迁移输入、验证用例和上游参考。
