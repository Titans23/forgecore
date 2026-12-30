"""Async Harness for explicit, trusted plugins and an injected model client."""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re

from forge_core.events import event_dict as event_dict
from forge_core.agents import AgentDefinition
from forge_core.messages import UserInput
from forge_core.observability.sanitize import sanitize
from forge_core.permissions.policy import PermissionRule, SessionPolicy
from forge_core.plugins import PluginHost
from forge_core.runtime.children import NeutralChildren
from forge_core.runtime.factory import open_runtime
from forge_core.runtime.ports import RuntimeParts
from forge_core.events.conversation import TurnCompleted, TurnResult
from forge_core.tools.registry import ToolRegistry
from forge_core.sessions.store import project_storage_key


@dataclass(frozen=True, slots=True)
class SessionOptions:
    data_root: Path
    agent: AgentDefinition = field(default_factory=AgentDefinition)
    caller_deadline: float | None = None

    def __post_init__(self):
        if self.data_root is None or not str(self.data_root).strip():
            raise ValueError("A private data_root is required")
        object.__setattr__(self, "data_root", Path(self.data_root).expanduser().resolve())
        if not isinstance(self.agent, AgentDefinition) or self.agent.base != "core":
            raise ValueError("Only neutral Core agents are supported")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", self.agent.name) or self.agent.name.endswith("."):
            raise ValueError("Invalid agent scope")
        if self.agent.role_models:
            raise ValueError("Provider aliases require a host model registry")
        if self.caller_deadline is not None and (
                isinstance(self.caller_deadline, bool) or not math.isfinite(self.caller_deadline)):
            raise ValueError("caller_deadline must be a finite monotonic timestamp")


def _private_path(data_root, *parts):
    path = data_root.joinpath(*parts)
    if path.resolve() != path:
        raise ValueError("Session path escapes or aliases another private scope")
    return path


def _capability(owner, effect):
    return f"plugin.{owner}.read" if effect == "read_only" else None


class _JournalAuthorizer:
    """Record this session's decisions even when a child borrows its parent's policy."""
    def __init__(self, delegate, journal):
        self.delegate = delegate.delegate if isinstance(delegate, _JournalAuthorizer) else delegate
        self.journal = journal

    async def authorize(self, request):
        decision = await self.delegate.authorize(request)
        self.journal.append("permission_decided", sanitize(asdict(decision)))
        return decision


class _Composition:
    def __init__(self, options, host, authorizer):
        self.options = options
        self.host = host
        self.authorizer = authorizer

    def assemble(self, scope, state, journal, client):
        grants = {_capability(owner, "read_only") for owner in self.host.loaded} if self.host else set()
        policy = self.authorizer if self.authorizer is not None else SessionPolicy(
            capabilities=grants, rules=[PermissionRule("allow", name) for name in sorted(grants)])
        journal.append("agent_configuration", {"name": self.options.agent.name, "base": "core",
                                               "workspace": None})
        return RuntimeParts(
            ToolRegistry(), authorizer=_JournalAuthorizer(policy, journal), caller_deadline=self.options.caller_deadline,
            artifact_dir=_private_path(scope, "context", journal.session_id),
        )


class HarnessSession:
    """One session, sequential turns, consumer-owned streaming and explicit cancellation."""
    def __init__(self, conversation, journal, backend, recorder):
        self.conversation, self._journal = conversation, journal
        self._backend, self.recorder = backend, recorder
        self._task = None
        self._closed = False
        self._close_task = None
        self.cleanup = None

    @property
    def backend(self):
        executor = self.conversation.tool_executor
        return getattr(executor, "backend", self._backend)

    @property
    def journal(self):
        return self.conversation.session_journal or self._journal

    @classmethod
    async def open(cls, options: SessionOptions, *, model_client_factory=None, provider_config=None, authorizer=None,
                   model_plan=None, profiles=None, registry=None, model_limiter=None,
                   trajectory_recorder=None, continue_session=False, resume_identifier=None,
                   fork_session=False, model_override=None, defer_new_session=False, convert_history=None):
        if model_client_factory is None:
            if provider_config is None and model_plan is None:
                raise ValueError("A model_client_factory is required")
            if model_plan is not None and (provider_config is not None or profiles is None):
                raise ValueError("Use a model plan with authorized profiles or one provider config")
            if model_plan is not None:
                profiles = dict(profiles)
        scope = _private_path(options.data_root, "agents", options.agent.name)
        project = _private_path(options.data_root, "projects", project_storage_key(scope))
        _private_path(project, "sessions")
        _private_path(project, "index.json")
        scope.mkdir(parents=True, exist_ok=True, mode=0o700)
        host = None
        if options.agent.plugins:
            host = await PluginHost(data_root=options.data_root, capability_mapper=_capability).load(options.agent.plugins)
            if host.providers and provider_config is None and model_plan is None and registry is None:
                error = ValueError("Model provider plugins require a host model registry")
                error.plugin_cleanup = await host.close()
                raise error
        if model_client_factory is None:
            from forge_core.models import ProviderRegistry, create_model_client, gateway_for_plan

            def model_client_factory():
                if registry is not None and host and host.providers:
                    raise ValueError('Cannot mix an external registry and plugin providers')
                providers = registry if registry is not None else ProviderRegistry(
                    host.providers if host else None, plugin_capabilities=host.provider_capabilities if host else None)
                if model_plan is not None:
                    return gateway_for_plan(model_plan, profiles, registry=providers, limiter=model_limiter).prepare()
                return create_model_client(provider_config, registry=providers, limiter=model_limiter)
        conversation, journal, _ = await open_runtime(
            scope, data_root=options.data_root, agent=options.agent,
            model_client_factory=model_client_factory, plugin_host=host,
            composition=_Composition(options, host, authorizer),
            continue_session=continue_session, resume_identifier=resume_identifier, fork_session=fork_session,
            model_override=model_override, defer_new_session=defer_new_session, convert_history=convert_history,
        )
        conversation.session_options = options
        conversation.child_factory = NeutralChildren(conversation, cls.open, model_client_factory)
        return cls(conversation, journal, None, trajectory_recorder)

    @property
    def session_id(self):
        return self.journal.session_id

    @property
    def running(self):
        return self._task is not None

    def queue_input(self, prompt: UserInput, *, follow_up=False):
        if self._closed:
            raise RuntimeError('Session is closed')
        return self.conversation.queue_input(prompt, follow_up=follow_up)

    @property
    def pending_inputs(self):
        return self.conversation.inbox.pending

    async def run_next(self):
        item = self.conversation.inbox.peek()
        if item is None:
            raise ValueError('No queued input')
        result = None
        async for event in self.stream(item['content'], input_id=item['id']):
            if isinstance(event, TurnCompleted):
                result = event.result
        if result is None:
            raise RuntimeError('Harness ended without a terminal result')
        return result

    async def stream(self, prompt: UserInput, *, input_id=None):
        if self._closed or self.running:
            raise RuntimeError('Session is closed or already running a turn')
        from forge_core.messages import normalize_input
        prompt = normalize_input(prompt)
        self._task = asyncio.current_task()
        try:
            if self.recorder is not None:
                self.recorder.record_user_message(prompt)
            async with aclosing(self.conversation.stream(prompt, **({'input_id': input_id} if input_id else {}))) as stream:
                async for event in stream:
                    if self.recorder is not None:
                        self.recorder.record_event(event)
                    yield event
                    if self._task.cancelling():
                        # Deliver a pending cancel once, before closing streams.
                        # A caught cancellation may leave cancelling() nonzero.
                        await asyncio.sleep(0)
        except Exception as error:
            if self.recorder is not None:
                self.recorder.record_error(error)
            raise
        finally:
            self._task = None

    async def run(self, prompt: UserInput) -> TurnResult:
        result = None
        async for event in self.stream(prompt):
            if isinstance(event, TurnCompleted):
                result = event.result
        if result is None:
            raise RuntimeError('Harness ended without a terminal result')
        return result

    async def set_model(self, *, model_client_factory=None, provider_config=None, registry=None,
                        model_plan=None, profiles=None, model_limiter=None):
        """Change an idle SDK session using explicit grants. Never discover host credentials."""
        from forge_core.models import create_model_client, gateway_for_plan
        from forge_core.runtime.factory import switch_model
        if self._closed or self.running:
            raise RuntimeError('Model changes require an idle open session')
        if model_client_factory is None:
            if model_plan is not None and provider_config is None and profiles is not None:
                profiles = dict(profiles)
                def model_client_factory():
                    return gateway_for_plan(model_plan, profiles, registry=registry, limiter=model_limiter).prepare()
            elif provider_config is not None and model_plan is None:
                def model_client_factory():
                    return create_model_client(provider_config, registry=registry, limiter=model_limiter)
            else:
                raise ValueError('Specify one authorized model configuration or plan')
        selection = await switch_model(self.conversation, model_client_factory, alias='default', selection={})
        self.conversation.child_factory = NeutralChildren(self.conversation, type(self).open, model_client_factory)
        return selection

    def cancel(self):
        if self._task is None:
            return False
        self._task.cancel()
        return True

    def add_completion_check(self, name, callback):
        """Add a deterministic check returning unmet reasons; never grants authority."""
        if self._closed or self.running:
            raise RuntimeError('Checks must be registered at an idle session boundary')
        if not name or name in self.conversation.completion_checks or not callable(callback):
            raise ValueError('Completion check needs a unique name and callable')
        self.conversation.completion_checks[name] = callback

    def service(self, name):
        """Access an explicitly loaded plugin service, including a channel adapter."""
        host = getattr(self.conversation, 'plugin_host', None)
        if self._closed or host is None or name not in host.services:
            raise ValueError('Service is not available in this open session')
        return host.services[name]

    async def close(self):
        if self._task is asyncio.current_task():
            raise RuntimeError('Close the stream before closing its session')
        if self._close_task is None:
            self._closed = True
            self._close_task = asyncio.create_task(self._close())
        return await asyncio.shield(self._close_task)

    async def _close(self):
        if self._task is not None:
            task = self._task
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        try:
            self.cleanup = await self.conversation.runtime_close()
            if not self.journal.write_uncertain:
                self.journal.record_stopped()
        except BaseException as error:
            self.cleanup = {"state": "unknown", "reason": type(error).__name__, "runtime": self.cleanup}
            error.cleanup_report = self.cleanup
            raise
        return self.cleanup

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, error, traceback):
        try:
            await self.close()
        except (Exception, asyncio.CancelledError) as close_error:
            if error is None:
                raise
            error.add_note(f'Session close also failed: {close_error}')
            error.cleanup_report = self.cleanup
        if error is not None and self.cleanup and self.cleanup.get("state") != "clean":
            error.cleanup_report = self.cleanup
