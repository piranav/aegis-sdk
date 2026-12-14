"""HTTP client for the hosted Aegis API gateway."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import httpx
from pydantic import BaseModel, Field

from aegis_sdk.errors import AegisGatewayError
from aegis_sdk.telemetry.events import TelemetryIngestResult
from aegis_sdk.types import ActionContext, GovernanceDecision


class GatewayConfirmation(BaseModel):
    """A question the agent must ask its user before an escalated call can run."""

    id: str
    question: str
    agent_instruction: str
    expires_at: datetime | None = None


class GatewayEvaluationResponse(GovernanceDecision):
    """Decision response returned by the API gateway."""

    audit_id: str = Field(description="Audit id used to correlate result evaluation")
    confirmation: GatewayConfirmation | None = None


class AegisGatewayClient:
    """Small synchronous client for API-keyed Aegis gateway evaluation.

    The dashboard-generated agent API key is sent as a bearer token. Full keys
    are never persisted by the gateway and should be supplied from the agent
    runtime environment.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float | httpx.Timeout = 30.0,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if not api_key:
            raise ValueError("api_key is required")
        if client is not None and transport is not None:
            raise ValueError("Pass either client or transport, not both")

        url = httpx.URL(base_url)
        local = url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"}
        if (
            not url.host
            or (url.scheme != "https" and not local)
            or url.userinfo
            or url.query
            or url.fragment
            or "\\" in base_url
        ):
            raise ValueError("Use HTTPS or loopback HTTP without credentials, query or fragment")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=timeout, transport=transport)

    @classmethod
    def from_env(
        cls,
        *,
        base_url_env: str = "AEGIS_API_URL",
        api_key_env: str = "AEGIS_API_KEY",
        timeout_env: str = "AEGIS_GATEWAY_TIMEOUT_SECONDS",
        default_base_url: str = "http://127.0.0.1:8080",
        timeout: float | httpx.Timeout | None = None,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> AegisGatewayClient:
        """Build a gateway client from the standard agent-runtime environment."""

        base_url = os.getenv(base_url_env, default_base_url)
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"{api_key_env} is required")
        resolved_timeout = timeout
        if resolved_timeout is None:
            resolved_timeout = float(os.getenv(timeout_env, "30"))
        return cls(
            base_url,
            api_key,
            timeout=resolved_timeout,
            client=client,
            transport=transport,
        )

    def __enter__(self) -> AegisGatewayClient:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def evaluate(
        self,
        action: ActionContext | Mapping[str, Any],
        *,
        confirmation_id: str | None = None,
    ) -> GatewayEvaluationResponse:
        """Evaluate an agent tool call through ``POST /v1/evaluate``.

        ``confirmation_id`` retries a call the user confirmed in the conversation.
        """

        payload = _action_payload(action)
        if confirmation_id:
            payload["confirmation_id"] = confirmation_id
        response = self._request("POST", "/v1/evaluate", json=payload)
        return GatewayEvaluationResponse.model_validate(response.json())

    def evaluate_result(
        self,
        audit_id: str,
        result: str,
        result_metadata: Mapping[str, Any] | None = None,
    ) -> GatewayEvaluationResponse:
        """Evaluate a tool result through ``POST /v1/evaluate_result``."""

        response = self._request(
            "POST",
            "/v1/evaluate_result",
            json={
                "audit_id": audit_id,
                "result": result,
                "result_metadata": dict(result_metadata or {}),
            },
        )
        return GatewayEvaluationResponse.model_validate(response.json())

    def reply_to_confirmation(
        self,
        confirmation_id: str,
        message: str,
        *,
        user_id: str | None = None,
        agent_question: str | None = None,
        source: str = "conversation",
    ) -> dict[str, Any]:
        """Relay the user's answer to a confirmation question through
        ``POST /v1/confirmations/{id}/reply``. Integrations call this, not agents.

        ``agent_question`` is the agent's own wording when it asked before calling the tool.
        """

        body: dict[str, Any] = {"message": message, "user_id": user_id, "source": source}
        if agent_question:
            body["agent_question"] = agent_question
        return self._request(
            "POST", f"/v1/confirmations/{confirmation_id}/reply", json=body
        ).json()

    def send_telemetry(self, events: Sequence[Mapping[str, Any]]) -> TelemetryIngestResult:
        """Report a batch of telemetry events through ``POST /v1/telemetry/events``.

        Most callers use ``AegisTelemetry``, which batches and sends in the background.
        """

        response = self._request("POST", "/v1/telemetry/events", json={"events": list(events)})
        return TelemetryIngestResult.model_validate(response.json())

    def put_inventory_manifest(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        """Replace this agent's declared components through ``PUT /v1/inventory/manifest``.

        Most callers use ``AegisInventory``, which sends only when the manifest changes.
        """

        return self._request("PUT", "/v1/inventory/manifest", json=dict(manifest)).json()

    def send_inventory_usage(self, usages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Report component usage through ``POST /v1/inventory/usage``."""

        return self._request("POST", "/v1/inventory/usage", json={"usages": list(usages)}).json()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        headers = kwargs.pop("headers", {})
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **headers,
        }
        try:
            response = self._client.request(
                method,
                f"{self.base_url}{path}",
                headers=headers,
                follow_redirects=False,
                **kwargs,
            )
        except httpx.TimeoutException as exc:
            raise AegisGatewayError(
                f"Aegis gateway timed out calling {path}",
            ) from exc
        except httpx.RequestError as exc:
            raise AegisGatewayError(
                f"Aegis gateway request failed calling {path}: {exc}",
            ) from exc
        if not response.is_success:
            raise AegisGatewayError(
                _error_message(response),
                status_code=response.status_code,
                response=response,
            )
        return response


def _action_payload(action: ActionContext | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(action, ActionContext):
        return action.model_dump(mode="json")
    return dict(action)


def _error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
        detail = payload.get("detail") if isinstance(payload, dict) else None
    except ValueError:
        detail = None
    if isinstance(detail, str) and detail:
        return detail
    return f"Aegis gateway request failed with HTTP {response.status_code}"
