from __future__ import annotations

import time
import httpx

from aegis_llm.models.base import BaseLLM, LLMResponse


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
        start = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            response = client.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return LLMResponse(
            text=data.get("response", "").strip(),
            latency_ms=round(elapsed_ms, 2),
            model_name=self.model_name,
        )
