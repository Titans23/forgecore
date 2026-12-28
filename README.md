# ForgeCore

ForgeCore 是独立的 Python 发行包，发行名为 `forge-core`，导入名为 `forge_core`。
当前版本提供消息、工具结果、运行时事件类型、事件校验、观测上下文、用量计价和脱敏。
支持会话日志、消息队列、分支、故障恢复和只读导出。工具目录、授权规则、可信插件、模型流观察和历史压缩可单独使用。
可直接使用 `forge_core.runtime.agent_loop.Conversation` 和注入的模型客户端执行回合。
ForgeCode 复用同一个循环，负责公开会话 SDK、模型供应商适配和编程功能。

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
后续执行复核原文件并在全新的仓外虚拟环境安装。单独构建和跨平台复核见[迁移说明](docs/migration.md)。
请勿将虚拟环境、构建产物、凭据或会话数据提交到版本库。

## 许可和来源

根目录与 Python 发行包保留原始 MIT 许可和版权声明。
[来源表](docs/origins.csv) 按批次记录原仓库、完整提交、
文件路径与 SHA-256、符号、目标路径、验证用例和许可。未提交的差异需要单独记录。
