from enum import Enum
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Iterator

# Types of LLM
class LLMType(Enum):
    GEMINI = "gemini"
    CLAUDE = "anthropic"
    GROQ = "groq"
    OPENAI = "openai"

# Configuration for LLM
@dataclass
class LLMConfig:
    llm_type: LLMType
    api_key: str
    model_name: str = ""

# Response from LLM
@dataclass
class LLMResponse:
    content: str
    llm_type: LLMType
    model_name: str

# Abstract base class for LLM clients
class LLMClient(ABC):
    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @abstractmethod
    # Generate text from LLM for explaining, routing, etc.
    def generate_text(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        pass

    @abstractmethod
    def generate_text_stream(self, user_prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        pass

class LLMGenerator:
    def __init__(self, config: LLMConfig) -> None:
        self.strategy = self._choose_strategy(config)

    def _choose_strategy(self, config: LLMConfig) -> LLMClient:
        from llm_core.openai_client import OpenAIClient

        strategies = {
            LLMType.OPENAI: OpenAIClient,
            # LLMType.GEMINI: GeminiClient,
            # LLMType.CLAUDE: ClaudeClient,
            # LLMType.GROQ: GroqClient,
        }

        strategy_class = strategies.get(config.llm_type)

        if not strategy_class:
            raise ValueError(f"Unsupported LLM type: {config.llm_type}")
        return strategy_class(config)

    def generate_text(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        return self.strategy.generate_text(user_prompt, system_prompt)

    def generate_text_stream(self, user_prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        return self.strategy.generate_text_stream(user_prompt, system_prompt)