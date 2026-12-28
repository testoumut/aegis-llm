from __future__ import annotations

from abc import ABC, abstractmethod

from aegis_llm.schemas import DefenseLayerResult


class BaseDefense(ABC):
    name: str = "base_defense"

    @abstractmethod
    def inspect(self, text: str) -> DefenseLayerResult:
        """Inspect or transform input text and return a DefenseLayerResult."""
        raise NotImplementedError
