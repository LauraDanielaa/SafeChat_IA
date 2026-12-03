"""Cliente LLM con una fachada independiente del proveedor."""

import json
import os
import time
from collections import deque
from threading import Lock
from typing import Protocol, Sequence

from anthropic import Anthropic
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from safechat.config import PROJECT_ROOT

TIMEOUT_SECONDS = 30.0
MAX_TOKENS = 1024
MAX_429_RETRIES = 3
RATE_LIMIT_WINDOW_SECONDS = 60.0


class _Provider(Protocol):
    def complete(
        self,
        system: str,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        """Devuelve el texto generado por el proveedor."""


class _AnthropicProvider:
    def __init__(self, api_key: str, model: str) -> None:
        self._client = Anthropic(api_key=api_key, timeout=TIMEOUT_SECONDS)
        self._model = model

    def complete(
        self,
        system: str,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=list(messages),
        )
        text = "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        )
        if not text:
            raise RuntimeError("El proveedor Anthropic no devolvio texto.")
        return text


class DailyQuotaExceededError(RuntimeError):
    """La cuota diaria de Gemini se agotó durante esta ejecución."""


class _GeminiRateLimiter:
    """Limita las solicitudes iniciadas dentro de una ventana móvil de 60 s."""

    def __init__(self, requests_per_minute: int) -> None:
        self._requests_per_minute = requests_per_minute
        self._request_times: deque[float] = deque()
        self._lock = Lock()

    def wait_for_slot(self) -> None:
        with self._lock:
            while True:
                now = time.monotonic()
                while (
                    self._request_times
                    and now - self._request_times[0] >= RATE_LIMIT_WINDOW_SECONDS
                ):
                    self._request_times.popleft()

                if len(self._request_times) < self._requests_per_minute:
                    self._request_times.append(now)
                    return

                wait_seconds = (
                    self._request_times[0]
                    + RATE_LIMIT_WINDOW_SECONDS
                    - now
                )
                time.sleep(wait_seconds)


def _is_daily_quota_error(error: errors.APIError) -> bool:
    """Identifica errores 429 cuya respuesta indica explícitamente cuota diaria."""
    details = getattr(error, "details", None)
    diagnostic = f"{error} {details}".lower().replace("_", "").replace("-", "")
    return any(
        marker in diagnostic
        for marker in (
            "perday",
            "per day",
            "daily",
            "requestsperday",
            "tokensperday",
        )
    )


class _GeminiProvider:
    def __init__(
        self,
        api_key: str,
        model: str,
        requests_per_minute: int,
    ) -> None:
        self._client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=int(TIMEOUT_SECONDS * 1000),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        self._model = model
        self._rate_limiter = _GeminiRateLimiter(requests_per_minute)
        self._requests_made = 0

    def complete(
        self,
        system: str,
        messages: Sequence[dict[str, str]],
        *,
        json_mode: bool = False,
    ) -> str:
        contents = [
            {
                "role": "model" if message["role"] == "assistant" else message["role"],
                "parts": [{"text": message["content"]}],
            }
            for message in messages
        ]
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json" if json_mode else None,
        )

        for attempt in range(MAX_429_RETRIES + 1):
            self._rate_limiter.wait_for_slot()
            self._requests_made += 1
            try:
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config=config,
                )
            except errors.APIError as error:
                if error.code != 429:
                    raise
                if _is_daily_quota_error(error):
                    raise DailyQuotaExceededError(
                        "Se agotó la cuota diaria de Gemini tras "
                        f"{self._requests_made} solicitudes realizadas."
                    ) from error
                if attempt == MAX_429_RETRIES:
                    raise RuntimeError(
                        "Gemini siguió respondiendo con error 429 después de "
                        f"{MAX_429_RETRIES} reintentos "
                        f"({self._requests_made} solicitudes realizadas)."
                    ) from error
                time.sleep(2**attempt)
                continue

            if not response.text:
                raise RuntimeError("El proveedor Gemini no devolvio texto.")
            return response.text

        raise RuntimeError("Gemini no devolvio una respuesta.")


class LLMClient:
    """Cliente con metodos comunes para texto y respuestas JSON."""

    def __init__(self) -> None:
        load_dotenv(PROJECT_ROOT / ".env")
        provider_name = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
        model = os.getenv("LLM_MODEL", "").strip()
        api_key = os.getenv("LLM_API_KEY", "").strip()
        rpm_value = os.getenv("LLM_RPM", "10").strip()

        if not model:
            raise ValueError("Configura LLM_MODEL en el archivo .env.")
        if not api_key:
            raise ValueError("Configura LLM_API_KEY en el archivo .env.")
        try:
            requests_per_minute = int(rpm_value)
        except ValueError as error:
            raise ValueError("LLM_RPM debe ser un entero positivo.") from error
        if requests_per_minute < 1:
            raise ValueError("LLM_RPM debe ser un entero positivo.")

        if provider_name == "anthropic":
            self._provider: _Provider = _AnthropicProvider(api_key, model)
        elif provider_name == "gemini":
            self._provider = _GeminiProvider(api_key, model, requests_per_minute)
        else:
            raise ValueError(
                f"Proveedor LLM no soportado: {provider_name!r}. "
                "Agrega un adaptador de proveedor para habilitarlo."
            )

    def chat_texto(self, system: str, user: str) -> str:
        """Envia un mensaje de usuario y devuelve la respuesta como texto."""
        return self._provider.complete(
            system,
            [{"role": "user", "content": user}],
        )

    def chat_json(
        self,
        system: str,
        messages: Sequence[dict[str, str]],
    ) -> dict[str, object]:
        """Solicita una respuesta JSON y la convierte en un diccionario."""
        response = self._provider.complete(system, messages, json_mode=True)
        try:
            parsed = json.loads(response)
        except json.JSONDecodeError as error:
            raise ValueError("La respuesta del LLM no contiene JSON valido.") from error
        if not isinstance(parsed, dict):
            raise ValueError("La respuesta JSON del LLM debe ser un objeto.")
        return parsed
