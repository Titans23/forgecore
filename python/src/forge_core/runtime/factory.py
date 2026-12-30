"""One synchronous construction path for prepared scopes, new journals and recovery."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from inspect import iscoroutine, iscoroutinefunction
from pathlib import Path

from forge_core.agents import AgentDefinition
from forge_core.context.compactor import CompactionConfig
from forge_core.runtime.agent_loop import Conversation
from forge_core.runtime.ports import RuntimeParts, SessionComposition
from forge_core.runtime.startup import ModelStartup
from forge_core.sessions.errors import SessionError, UnsupportedDomainError
from forge_core.sessions.store import SessionStore
from forge_core.tools.registry import ToolRegistry


@dataclass(frozen=True)
class ModelRoute:
    """The host resolves credentials and optional aliases before creating a client."""
    create: Callable[[str], object]
    provider: str | None = None
    model: str = ""
    fork_default: str = ""
    provider_error: type[Exception] = ValueError


def create_runtime(
    scope: Path, *, store: SessionStore, resolve_model: Callable, agent,
    composition: SessionComposition | None = None, plugin_host=None,
    continue_session=False, resume_identifier=None, fork_session=False, model_override=None,
    defer_new_session=False, convert_history=None,
):
    """The caller owns prepared resources until the returned conversation takes over."""
    if model_override is not None and not fork_session:
        raise ValueError("model_override requires fork_session=True.")
    if scope.resolve() != store.project_root:
        raise ValueError("Session store does not match the requested scope")
    state = None
    override = model_override.strip() if model_override else ""
    if continue_session or resume_identifier is not None:
        state, journal = store.open(resume_identifier)
        if state.read_only_reason:
            raise UnsupportedDomainError(state.read_only_reason)
        if defer_new_session and not state.messages and state.active_task is None and not state.pending_inputs:
            raise SessionError("Session has no resumable conversation history.")
        if journal.read_only and not fork_session:
            raise SessionError("Legacy sessions are read-only; use --fork-session with --resume to continue.")

    route = resolve_model(state, fork_session)
    if state and state.info.provider and not fork_session and route.provider not in (None, state.info.provider):
        raise route.provider_error("Changing the provider of a stored session requires fork_session=True.")
    if state and fork_session:
        override = override or route.fork_default
        if not override and state.info.provider and route.provider not in (None, state.info.provider):
            override = route.model
    selected = override or (state.info.model if state else "") or route.model
    model = route.create(selected)
    provider = route.provider if route.provider is not None else str(getattr(model, "provider", ""))
    actual = str(getattr(model, "model", ""))

    if state is None:
        journal = store.create(model=actual or selected, provider=provider, deferred=defer_new_session)
    else:
        changed = bool(state.info.provider and provider != state.info.provider)
        if changed and not fork_session:
            raise route.provider_error("Changing the provider of a stored session requires fork_session=True.")
        if route.provider is None and actual:
            if override and actual != override:
                raise ValueError("Injected model does not match the requested model_override")
            if state.info.model and actual != state.info.model and not fork_session:
                raise ValueError("Changing a stored model requires fork_session=True.")
            selected = actual
        if fork_session:
            history = list(state.messages)
            if provider != state.info.provider or selected != state.info.model:
                if convert_history is None:
                    raise ValueError("Changing model or provider requires a history conversion")
                history = convert_history(history)
            journal = store.fork(state, messages=history, task=state.active_task, model=selected,
                                 provider=provider, preserve_model_selection=False)
            state = store.load(journal.session_id)

    parts = (composition.assemble(scope, state, journal, model)
             if composition is not None else RuntimeParts(ToolRegistry()))
    registry = parts.registry
    if plugin_host is not None:
        plugin_host.bind_registry(registry)
    options = dict(
        client=model, registry=registry, initial_messages=list(state.messages) if state else None,
        session_journal=journal, hook_manager=parts.hooks, system_prompt=agent.system_prompt,
        max_parallel_tools=agent.max_parallel_tools,
        context_config=CompactionConfig(**agent.context_options) if agent.context_options else None,
    )
    if parts.authorizer is not None:
        options["permission_manager"] = parts.authorizer
    if parts.turn_policy is not None:
        options["turn_policy"] = parts.turn_policy
    if parts.handlers is not None:
        options["handlers"] = parts.handlers
    if parts.conversation_factory is None:
        conversation = Conversation(**options, caller_deadline=parts.caller_deadline,
                                    artifact_dir=parts.artifact_dir, event_recorder=parts.recorder)
        conversation.backend = None
        conversation.session_store = store
    else:
        conversation = parts.conversation_factory(**options)
    conversation.agent_definition = agent
    conversation.child_factory = parts.child_factory
    if plugin_host is not None:
        plugin_host.bind(conversation)
    if agent.tools is not None:
        unknown = set(agent.tools) - set(registry.names)
        if unknown:
            raise ValueError(f"Unknown tools: {sorted(unknown)}")
        for name in registry.names:
            if name not in agent.tools:
                registry.unregister(name)
        conversation.tools = registry.definitions
        conversation.finish_protocol = registry.has_submission
    if state is not None:
        if hasattr(conversation, "verification_history"):
            conversation.verification_history = list(state.verification_history)
        if hasattr(conversation, "inbox"):
            conversation.inbox.restore(state.pending_inputs)
        if not fork_session:
            journal.record_resumed()
    return conversation, journal, state


async def open_runtime(scope: Path, *, data_root: Path, model_client_factory, plugin_host=None,
                       composition=None, agent=None, store=None, **resume):
    """Open an injected neutral model. The host never discovers credentials or providers."""
    startup = ModelStartup(model_client_factory)

    def create(selected):
        if not callable(model_client_factory):
            raise ValueError("A model_client_factory is required")
        model = startup.create()
        if iscoroutine(model):
            model.close()
            raise TypeError("The model factory must be synchronous")
        stream = getattr(model, "stream", None)
        if not callable(stream) or iscoroutinefunction(stream):
            raise TypeError("The model factory must return a streaming client")
        return model

    try:
        if store is None:
            store = SessionStore(scope, data_root=data_root)
        if store.data_root != data_root.resolve():
            raise ValueError("Session store does not match the private data root")
        result = create_runtime(scope, store=store, resolve_model=lambda state, fork: ModelRoute(create),
                                agent=agent or AgentDefinition(), plugin_host=plugin_host,
                                composition=composition, **resume)
    except BaseException as error:
        failures = await startup.close()
        if failures:
            error.cleanup_report = {"state": "unknown", "client_close_errors": failures}
        if plugin_host is not None:
            error.plugin_cleanup = await plugin_host.close()
        raise
    startup.release()
    return result


def resume_target(store, identifier, *, provider, allow_profile=False):
    """Validate the selected persisted branch before touching the active session."""
    state, journal = store.open(identifier)
    if state.read_only_reason:
        raise UnsupportedDomainError(state.read_only_reason)
    if journal.read_only:
        raise ValueError('Legacy sessions are read-only; fork one before continuing.')
    if state.info.provider and state.info.provider != provider and not (allow_profile and state.model_selection):
        raise ValueError('This session uses a different provider; open it with its profile or fork it.')
    if not state.messages and state.active_task is None and not state.pending_inputs:
        raise ValueError(f'Session {state.info.session_id} has no resumable conversation history.')
    return state, journal


def restore_history(conversation, state=None):
    """Restore messages and inbox in place. The host rebinds its domain services."""
    conversation.messages[:] = list(state.messages) if state else []
    conversation.context.reset_history()
    conversation._pending_hook_context.clear()
    conversation.inbox.restore(state.pending_inputs if state else ())


def branch_history(conversation, name=None):
    source = conversation.session_store.load(conversation.session_journal.session_id)
    return conversation.session_store.fork(
        source, messages=conversation.messages, task=conversation.active_task,
        model=str(getattr(conversation.client, 'model', source.info.model)), name=name)


def new_history(conversation):
    client = conversation.client
    return conversation.session_store.create(
        model=str(getattr(client, 'model', '')), provider=str(getattr(client, 'provider', '')),
        deferred=getattr(conversation, 'defer_new_sessions', False))


async def switch_model(conversation, create, *, alias, selection, create_router=None,
                       approve_images=None, invalid=ValueError):
    """Stage transports and portable history, then journal and publish without yielding."""
    from forge_core.context.manager import context_stats, request_output_tokens
    from forge_core.messages import portable_history
    from forge_core.models.registry import capabilities_for
    from forge_core.models.routing import contains_images

    c = conversation
    if c._running or c._close_task is not None or getattr(c, '_switching', False):
        raise RuntimeError('Model changes require an idle open session')
    journal = c.session_journal
    if journal is not None and getattr(journal, 'write_uncertain', False):
        raise SessionError('Reopen the journal before changing models')
    previous = {id(client) for client in c._model_clients() if client is not None}
    pending = ModelStartup(lambda factory: factory())
    c._switching = True
    try:
        client = pending.create(create)
        if not callable(getattr(client, 'stream', None)) or iscoroutinefunction(client.stream):
            raise TypeError('The model factory must return a streaming client')
        router = pending.create(create_router) if create_router else None
        if id(client) in previous or (router is not None and id(router) in previous):
            raise invalid('A different model needs a separate transport')
        history = portable_history(c.messages)
        caps = capabilities_for(client)
        if contains_images(history) and (not caps.accepts_images or not (
                approve_images if approve_images is not None else caps.model_input_modalities
                and 'image' in caps.model_input_modalities)):
            raise ValueError('Target must explicitly declare image input support for this history')
        window = selection.get('context_window', caps.context_window)
        output = selection.get('max_tokens', caps.max_output_tokens)
        if window is not None:
            c.context.config.pressure_threshold(window)
            stats = context_stats(history, system_prompt=c.system_prompt, tools=c._tool_definitions(),
                                  context_window_tokens=window, reserved_output_tokens=output or 1)
            if request_output_tokens(stats) <= 0:
                raise ValueError('Target context window is too small; compact explicitly or open a new session')
        selected = dict(selection)
        for key, attr in (('provider', 'provider'), ('model', 'model')):
            selected.setdefault(key, getattr(client, attr, ''))
        if journal is not None:
            journal.append('model_selected', {'alias': alias, 'selection': selected, 'messages': history})
        pending.release()
        c.retired_model_clients.extend([c.client, *c.role_model_clients.values()])
        c.role_model_clients.clear()
        if router is not None:
            c.retired_model_clients.append(c.intent_router.client)
            c.intent_router.client = router
        c.client = client
        c.messages[:] = history
        return selected
    except BaseException as error:
        pending.clients[:] = [c for c in pending.clients if id(c) not in previous]
        failures = await pending.close()
        if failures:
            error.cleanup_report = {'state': 'unknown', 'client_close_errors': failures}
        raise
    finally:
        c._switching = False
