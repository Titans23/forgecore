"""Foreground delegation within the current parent turn and its granted scope."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

from forge_core.runtime.ports import ChildRequest
from forge_core.runtime.turn_state import parent_turn


class _BorrowedClient:
    """A shared model remains owned by the parent, including on assembly failure."""
    def __init__(self, client):
        self.client = client

    def __getattr__(self, name):
        return getattr(self.client, name)

    async def aclose(self):
        pass


def _owner(client):
    while isinstance(client, _BorrowedClient):
        client = client.client
    return client


def child_models(parent, factory):
    def create(*args, **kwargs):
        result = factory(*args, **kwargs)
        if any(_owner(result) is _owner(client) for client in parent._model_clients() if client is not None):
            return _BorrowedClient(result)
        return result
    return create


def child_request(parent, definition, role):
    agent = parent.agent_definition
    if agent.base == "core" and definition.base != "core":
        raise ValueError("A core parent cannot grant coding capabilities")
    if definition.base != "core":
        authorize = getattr(getattr(parent, 'child_factory', None), 'validate_inheritance', None)
        if authorize is None:
            raise ValueError('Child domain requires explicit host authorization')
        authorize(definition)
    if not definition.enabled_features <= agent.enabled_features:
        raise ValueError("Child features must be inherited from the parent")
    if role != "worker" and (role in {"main", "summary"} or role not in agent.role_models):
        raise ValueError("Unknown child role")
    if definition.role_models:
        raise ValueError("Child role models are selected by the parent")
    if any(spec not in agent.plugins for spec in definition.plugins):
        raise ValueError("Child plugins must be inherited from the parent")
    available = set(parent.registry.names) if parent.registry is not None else set()
    if agent.tools is not None:
        available.intersection_update(agent.tools)
        if definition.tools is None:
            raise ValueError("Child tools must be a subset of the parent tools")
    if definition.tools is not None:
        if not set(definition.tools) <= available:
            raise ValueError("Child tools must be a subset of the parent tools")
        available.intersection_update(definition.tools)
    journal = parent.session_journal
    return ChildRequest(deepcopy(definition), role, journal.turn_id if journal else "",
                        frozenset(available), parent.session_store.data_root, parent.caller_deadline)


def _validate_child(parent, child, request):
    registry = child.conversation.registry
    if registry is None:
        return
    for name in registry.names:
        if (name not in request.tools or registry.effect(name) != parent.registry.effect(name)
                or registry.result_kind(name) != parent.registry.result_kind(name)
                or registry.provenance(name) != parent.registry.provenance(name)):
            raise ValueError("Child tool exceeds the parent's effective grant")


async def run_child(parent, prompt, definition, *, role="worker"):
    if not parent._running or parent.turn_state is None:
        raise RuntimeError("Managed children require an active parent turn")
    factory = getattr(parent, "child_factory", None)
    if factory is None:
        raise RuntimeError("A child factory is required")
    if not parent._kernel_owns_events:
        raise RuntimeError("Managed children require an active parent turn")
    request = child_request(parent, definition, role)
    journal = parent.session_journal
    token = parent_turn.set(parent.turn_state)
    try:
        child = await factory.open(request)
        primary = None
        try:
            _validate_child(parent, child, request)
            if journal is not None:
                journal.append("child_session_started", {"session_id": child.session_id, "role": role})
            result = await child.run(prompt)
        except BaseException as error:
            primary = error
            raise
        finally:
            cleanup_error = None
            try:
                cleanup = await child.close()
            except BaseException as error:
                cleanup_error = error
                cleanup = getattr(error, "cleanup_report", None) or {"state": "unknown", "reason": type(error).__name__}
            try:
                refresh = getattr(factory, "refresh", None)
                if refresh is not None:
                    await refresh(request)
            except BaseException as error:
                cleanup_error = cleanup_error or error
                cleanup = {"state": "unknown", "child": cleanup, "refresh": type(error).__name__}
            if cleanup_error is not None or cleanup and cleanup.get("state") != "clean":
                failure = primary or cleanup_error or RuntimeError("Child cleanup is unconfirmed")
                failure.cleanup_report = cleanup
                if journal is not None and not journal.write_uncertain:
                    try:
                        journal.append("child_cleanup_unknown", {"session_id": child.session_id, "cleanup": cleanup})
                    except Exception as error:
                        failure.add_note(f"Could not record child cleanup: {type(error).__name__}")
                if primary is None:
                    raise failure
        if journal is not None:
            journal.append("child_session_finished", {"session_id": child.session_id, "status": result.status})
        return result
    finally:
        parent_turn.reset(token)


class NeutralChildren:
    def __init__(self, parent, opener, model_factory):
        self.parent = parent
        self.opener = opener
        self.model_factory = model_factory

    async def open(self, request):
        if request.definition.base != "core":
            raise ValueError("A core parent cannot grant coding capabilities")
        options = replace(self.parent.session_options, agent=request.definition,
                          data_root=request.data_root, caller_deadline=request.deadline)
        return await self.opener(options, model_client_factory=child_models(self.parent, self.model_factory),
                                 authorizer=self.parent.permission_manager)
