"""Check the package's direct imports without executing its source."""

import ast
from pathlib import Path
import sys


PACKAGE = Path(__file__).resolve().parents[1] / "python/src/forge_core"
COMPATIBILITY = {"forge_core.runtime.state", "forge_core.runtime.chat_stream", "forge_core.runtime.capabilities"}
FORBIDDEN = {
    "forge", "benchmark", "evals", "serviceflow", "anthropic", "openai",
    "httpx", "typer", "rich", "prompt_toolkit", "yaml", "mcp",
}


# Only a selected adapter may import its own optional transport.
ADAPTERS = {
    "models/providers/openai.py": {"openai", "httpx"},
    "models/providers/anthropic.py": {"anthropic", "httpx"},
    "models/providers/gemini.py": {"httpx"},
}


def dynamic_loaders(tree: ast.Module) -> set[str]:
    names = {"__import__", "import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"importlib", "builtins"}:
            for alias in node.names:
                if alias.name in {"import_module", "__import__"} and alias.asname:
                    names.add(alias.asname)
    return names


def violations(package: Path) -> list[str]:
    errors = []
    for path in sorted(package.rglob("*.py")):
        name = path.relative_to(package).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)
        loaders = dynamic_loaders(tree)
        path_components = {node.right for node in ast.walk(tree)
                           if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and name in {'messages.py', 'runtime/runner.py'}:
                for operand in ast.walk(node):
                    if isinstance(operand, ast.Constant) and operand.value in ('run_command', 'verify', 'finish_task'):
                        errors.append(f'{name}:{node.lineno}: application tool dispatch belongs to a host')
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value.replace("\\", "/").casefold()
                if ("/" in value or node in path_components) and "forgecode" in value.split("/"):
                    errors.append(f"{name}:{node.lineno}: product checkout path")
                continue
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                imports = [node.module]
            elif isinstance(node, ast.Call):
                func = node.func
                loader = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
                if loader not in loaders:
                    continue
                arg = node.args[0] if node.args else next(
                    (kw.value for kw in node.keywords if kw.arg == "name"), None
                )
                if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                    errors.append(f"{name}:{node.lineno}: unresolved dynamic import")
                    continue
                imports = [arg.value]
            else:
                continue
            for module in imports:
                if module in COMPATIBILITY:
                    errors.append(f"{name}:{node.lineno}: internal use of compatibility path {module}")
                root = module.partition(".")[0]
                if root in FORBIDDEN and (root not in ADAPTERS.get(name, ()) or isinstance(node, ast.Call)):
                    errors.append(f"{name}:{node.lineno}: forbidden dependency {module}")
    return errors


def main() -> int:
    if not (PACKAGE / "__init__.py").is_file():
        sys.exit(f"Missing package at {PACKAGE}")
    errors = violations(PACKAGE)
    if errors:
        print(*errors, sep="\n", file=sys.stderr)
        return 1
    print("ForgeCore import boundaries passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
