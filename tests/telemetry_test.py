import os
from unittest import mock

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.resources import SERVICE_NAME, SERVICE_VERSION
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from xai_sdk import AsyncClient, Client
from xai_sdk.__about__ import __version__ as xai_sdk_version
from xai_sdk.chat import user
from xai_sdk.telemetry import Telemetry, config, get_tracer, should_disable_sensitive_attributes

from . import server


@pytest.fixture(autouse=True)
def reset_custom_provider(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "_custom_provider", None)


def provider_with_exporter() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def test_telemetry_creates_provider():
    telemetry = Telemetry()

    assert telemetry.provider is not None
    assert isinstance(telemetry.provider, TracerProvider)
    current_provider = otel_trace.get_tracer_provider()
    assert current_provider is telemetry.provider

    resource = telemetry.provider.resource
    attributes = resource.attributes

    assert attributes[SERVICE_NAME] == "xai-sdk"
    assert attributes[SERVICE_VERSION] == xai_sdk_version


def test_telemetry_uses_provided_provider():
    custom_provider = TracerProvider()
    telemetry = Telemetry(provider=custom_provider)

    assert telemetry.provider is custom_provider
    # Check that the global provider is not the custom provider
    assert otel_trace.get_tracer_provider() is not custom_provider


def test_provided_provider_receives_sync_client_spans():
    provider, exporter = provider_with_exporter()

    with server.run_test_server() as port:
        client = Client(api_key=server.API_KEY, api_host=f"localhost:{port}")
        Telemetry(provider=provider)
        client.chat.create("grok-4.6", messages=[user("Hello")]).sample()

    (span,) = exporter.get_finished_spans()
    assert span.name == "chat.sample grok-4.6"
    assert span.instrumentation_scope is not None
    assert span.instrumentation_scope.name == "xai_sdk.sync.chat"


@pytest.mark.asyncio(loop_scope="function")
async def test_provided_provider_receives_async_client_spans():
    provider, exporter = provider_with_exporter()
    Telemetry(provider=provider)

    with server.run_test_server() as port:
        client = AsyncClient(api_key=server.API_KEY, api_host=f"localhost:{port}")
        async for _ in client.chat.create("grok-4.6", messages=[user("Hello")]).stream():
            pass

    (span,) = exporter.get_finished_spans()
    assert span.name == "chat.stream grok-4.6"


def test_provided_provider_spans_nest_under_the_active_span():
    provider, exporter = provider_with_exporter()
    app_tracer = TracerProvider().get_tracer("my-app")
    Telemetry(provider=provider)

    with app_tracer.start_as_current_span("request") as parent:
        with get_tracer("test-tracer").start_as_current_span("child"):
            pass

    (span,) = exporter.get_finished_spans()
    assert span.parent == parent.get_span_context()


def test_last_telemetry_instance_decides_the_provider():
    first, first_exporter = provider_with_exporter()
    second, second_exporter = provider_with_exporter()
    tracer = get_tracer("test-tracer")

    Telemetry(provider=first)
    Telemetry(provider=second)
    tracer.start_span("span").end()

    assert first_exporter.get_finished_spans() == ()
    assert [span.name for span in second_exporter.get_finished_spans()] == ["span"]


def test_get_tracer_returns_tracer_by_default():
    tracer = get_tracer("test-tracer")
    assert isinstance(tracer, otel_trace.Tracer)
    assert not isinstance(tracer, otel_trace.NoOpTracer)


def test_get_tracer_returns_tracer_when_enabled():
    with mock.patch.dict(os.environ, {"XAI_SDK_DISABLE_TRACING": "0"}):
        tracer = get_tracer("test-tracer")
        assert isinstance(tracer, otel_trace.Tracer)
        assert not isinstance(tracer, otel_trace.NoOpTracer)


@pytest.mark.parametrize("disable_value", ["1", "true", "True", "TRUE"])
def test_get_tracer_returns_noop_tracer_when_disabled(disable_value):
    with mock.patch.dict(os.environ, {"XAI_SDK_DISABLE_TRACING": disable_value}):
        tracer = get_tracer("test-tracer")
        assert isinstance(tracer, otel_trace.NoOpTracer)


def test_should_disable_sensitive_attributes_returns_false_by_default():
    # By default, without env var, it should return False
    assert not should_disable_sensitive_attributes()


@pytest.mark.parametrize("disable_value", ["1", "true", "True", "TRUE"])
def test_should_disable_sensitive_attributes_returns_true_when_disabled(disable_value):
    with mock.patch.dict(os.environ, {"XAI_SDK_DISABLE_SENSITIVE_TELEMETRY_ATTRIBUTES": disable_value}):
        assert should_disable_sensitive_attributes()


@pytest.mark.parametrize("enable_value", ["0", "false", "False", "FALSE", "anything_else"])
def test_should_disable_sensitive_attributes_returns_false_when_enabled(enable_value):
    with mock.patch.dict(os.environ, {"XAI_SDK_DISABLE_SENSITIVE_TELEMETRY_ATTRIBUTES": enable_value}):
        assert not should_disable_sensitive_attributes()
