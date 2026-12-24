from abc import ABC, abstractmethod

import numpy as np


class EmbeddingProvider(ABC):
    signature: str

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit vector per input, in input order."""


class LLMProvider(ABC):
    @abstractmethod
    def extract(self, text: str) -> list[str]:
        """Extract atomic statements without introducing new claims."""

    @abstractmethod
    def summarize(self, texts: list[str], budget: int) -> str:
        """Produce a compact summary of the supplied branch."""
