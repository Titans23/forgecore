import asyncio
from dataclasses import replace
import json
import sys
from types import SimpleNamespace

import pytest


def plugin(tmp_path, name, body, requires=()):
    from forge_core.agents import PluginSpec
    path = tmp_path / name
    path.mkdir()
    (path / "plugin.py").write_text(body, encoding="utf-8")
    (path / "forge-plugin.json").write_text(json.dumps({
        "api_version": 1, "id": name, "requires": requires,
    }), encoding="utf-8")
    return PluginSpec(str(path), trusted=True)


def test_default_core_definition_and_trust(tmp_path):
    from forge_core.agents import AgentDefinition
    from forge_core.plugins import PluginError, PluginHost
    assert AgentDefinition().base == "core"
    assert AgentDefinition.from_dict(AgentDefinition().as_dict()) == AgentDefinition()
    spec = plugin(tmp_path, "blocked", "raise AssertionError('unexpected import')")
    a = plugin(tmp_path, "a", "raise AssertionError('unexpected import')", ["b"])
    b = plugin(tmp_path, "b", "raise AssertionError('unexpected import')", ["a"])
    for group, reason in [([replace(spec, trusted=False)], "trusted"), ([a], "Missing"),
                          ([a, b], "cycle"), ([replace(spec, requires=("none",))], "Missing")]:
        with pytest.raises(PluginError, match=reason):
            asyncio.run(PluginHost(data_root=tmp_path / "data").load(group))


def test_session_roots_ordinary_roles_and_exactly_once_close(tmp_path):
    from forge_core.plugins import PluginHost
    from forge_core.tools.registry import ToolRegistry
    spec = plugin(tmp_path, "lookup", """
def activate(ctx, config):
    marker = ctx.data_dir / 'calls'
    def lookup(args):
        marker.write_text('once')
        return 'WAITING'
    ctx.register_tool('verify', 'lookup', {'type':'object', 'required':['id']}, lookup)
    ctx.register_service('label', config.get('label'))
    ctx.effect(lambda: marker.with_name('closed').open('x').close())
""")

    async def run():
        hosts = []
        for name in ("first", "second"):
            host = PluginHost(data_root=tmp_path / name,
                              capability_mapper=lambda owner, effect: owner + "." + effect)
            await host.load([replace(spec, config={"label": name})])
            registry = ToolRegistry()
            host.bind_registry(registry)
            assert registry.result_kind("verify") == "ordinary" and not registry.has_background_tools
            assert registry.permission_request("verify", {}).capability == "lookup.read_only"
            assert registry.provenance("verify")["sandbox_covered"] is False
            assert "token-value" not in str(registry.audit_arguments("verify", {"text": "Bearer token-value"}))
            assert not (await registry.execute("verify", {})).success
            hosts.append((host, registry))
        first, second = hosts
        assert (await first[1].execute("verify", {"id": 1})).content == "WAITING"
        assert not (tmp_path / "second/plugins/lookup/calls").exists()
        for host, registry in hosts:
            assert (await host.close())["state"] == "clean"
            assert (await host.close())["state"] == "clean"
            assert not registry.names and not host.services and not host.tools and not host.loaded
        assert (tmp_path / "first/plugins/lookup/closed").exists()
        assert (tmp_path / "second/plugins/lookup/closed").exists()

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_failure_and_cancel_unload_in_reverse(tmp_path, cancel):
    from forge_core.plugins import PluginHost
    body = """
import asyncio
def track(ctx):
    path = ctx.data_dir.parent / 'order'
    with path.open('a') as out:
        out.write(ctx.plugin_id)
async def activate(ctx, config):
    ctx.effect(lambda: track(ctx))
    ctx.register_service(ctx.plugin_id, True)
    if config.get('fail'):
        if config.get('cancel'):
            raise asyncio.CancelledError()
        raise RuntimeError('activation failed')
"""
    first = plugin(tmp_path, "a", body)
    second = replace(plugin(tmp_path, "b", body, ["a"]), config={"fail": True, "cancel": cancel})
    host = PluginHost(data_root=tmp_path / "data")
    previous = set(sys.modules)
    with pytest.raises(asyncio.CancelledError if cancel else RuntimeError):
        asyncio.run(host.load([second, first]))
    assert not host.services and not host.loaded and not host.cleanups
    assert (tmp_path / "data/plugins/order").read_text() == "ba"
    assert not any(k.startswith("_forge_plugin_") for k in set(sys.modules) - previous)


def test_neutral_host_denies_sandbox_and_wider_children(tmp_path):
    from forge_core.plugins import PluginContext, PluginError, PluginHost
    from forge_core.agents import AgentDefinition
    host = PluginHost(data_root=tmp_path)
    ctx = PluginContext(host, "test")
    with pytest.raises(PluginError):
        ctx.register_sandbox_provider("extra", lambda: None)
    host.conversation = SimpleNamespace(agent_definition=AgentDefinition(tools=("lookup",)))
    with pytest.raises(ValueError, match="subset"):
        asyncio.run(ctx.run_child("hi", AgentDefinition(tools=("write",))))


def test_failed_binding_does_not_unregister_existing_tools(tmp_path):
    from forge_core.plugins import PluginContext, PluginHost
    from forge_core.tools.registry import ToolRegistry

    first, second = PluginHost(data_root=tmp_path / "a"), PluginHost(data_root=tmp_path / "b")
    registry = ToolRegistry()
    for host, names in [(first, ["reserved"]), (second, ["partial", "reserved"])]:
        for name in names:
            PluginContext(host, "plugin").register_tool(name, name, {"type": "object"}, lambda args: "ok")
    first.bind_registry(registry)
    with pytest.raises(ValueError):
        second.bind_registry(registry)
    assert registry.names == ("reserved",) and registry.implementation("reserved") is first.tools["reserved"]
    asyncio.run(second.close())
    asyncio.run(first.close())
