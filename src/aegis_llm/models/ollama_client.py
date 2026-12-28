from __future__ import annotations

import time

import httpx

from aegis_llm.models.base import BaseLLM, LLMResponse


class OllamaConnectionError(RuntimeError):
    """Raised when communicating with the local Ollama server fails."""


class OllamaClient(BaseLLM):
    def __init__(
        self,
        model_name: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        timeout: float = 60.0,
        temperature: float = 0.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "system": system_prompt,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        url = f"{self.base_url}/api/generate"
        start = time.perf_counter()

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
                data = response.json()
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(
                f"Could not connect to Ollama server at {self.base_url}. "
                "Make sure Ollama is running (`ollama serve`) and reachable."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaConnectionError(
                f"Timed out after {self.timeout:.1f}s waiting for Ollama model "
                f"'{self.model_name}' at {self.base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            hint = (
                f" Verify the model is pulled with `ollama pull {self.model_name}`."
                if status == 404
                else ""
            )
            raise OllamaConnectionError(
                f"Ollama server returned HTTP {status} for model '{self.model_name}' "
                f"at {self.base_url}.{hint}"
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"HTTP error communicating with Ollama at {self.base_url}: {exc}"
            ) from exc
        except ValueError as exc:
            raise OllamaConnectionError(
                f"Received invalid JSON response from Ollama at {self.base_url}."
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        raw_text = data.get("response", "") if isinstance(data, dict) else ""

        return LLMResponse(
            text=str(raw_text).strip(),
            latency_ms=round(elapsed_ms, 2),
            model_name=self.model_name,
        )
