# ForgeCore

ForgeCore 是独立的 Python 发行包，发行名为 `forge-core`，导入名为 `forge_core`。
当前版本只提供包结构和版本信息。Agent 循环、会话和插件仍由 ForgeCode 提供。

## 本地开发

在仓库根目录使用 Python 3.12 或更新版本以及 uv。虚拟环境位于 `python/.venv`。

```sh
uv sync --project python --locked --group dev
uv run --project python --no-sync python -I -B -m pytest -q python/tests
uv build --wheel --out-dir dist python
```

构建产物只用于本地验证。请勿将虚拟环境、构建产物、凭据或会话数据提交到版本库。

## 许可和来源

根目录与 Python 发行包保留原始 MIT 许可和版权声明。
[来源表](docs/origins.csv) 初始只有表头。迁入源码时按批次记录原仓库、完整提交、
文件路径与 SHA-256、符号、目标路径、验证用例和许可。未提交的差异需要单独记录。
