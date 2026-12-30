"""Unified model API. SDKs are imported only when a transport is selected."""
from .client import Binding, ModelClient, ProviderConfig
from .api import create_model_client, gateway_for_plan, ModelPlan, ModelRequest, ModelStrategy, ModelTarget, Requirements
from .gateway import ModelGateway
from .errors import ProviderError
from .rate_limit import RequestLimiter
from .registry import PROVIDERS, ProviderInfo, ProviderRegistry, capabilities_for
from forge_core.models.capabilities import ModelCapabilities
from forge_core.models.errors import ModelCallError, ModelProtocolError

__all__ = [
    'PROVIDERS', 'ProviderInfo', 'capabilities_for', 'create_model_client', 'gateway_for_plan', 'Binding', 'ModelCapabilities', 'ModelClient', 'ModelGateway', 'ModelPlan', 'ModelRequest',
    'ModelStrategy', 'ModelTarget', 'ProviderConfig', 'ProviderRegistry', 'ProviderError',
    'RequestLimiter', 'Requirements', 'ModelCallError', 'ModelProtocolError',
]
