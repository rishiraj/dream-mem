import os

from ..config import ProviderConfig
from .gemini import GeminiProvider
from .local import LocalDeterministicProvider
from .openai_compat import OpenAICompatProvider


def make_provider(config):
    name = os.getenv("DREAM_MEM_PROVIDER", config.name)
    if name == "minilm":
        from .minilm import MiniLMProvider

        return MiniLMProvider()
    if name == "local":
        return LocalDeterministicProvider()
    # Switching vendors must never send the new credential to the previous URL.
    selected = (
        config
        if name == config.name
        else ProviderConfig(name=name, retries=config.retries, timeout=config.timeout)
    )
    return GeminiProvider(selected) if name == "gemini" else OpenAICompatProvider(selected)
