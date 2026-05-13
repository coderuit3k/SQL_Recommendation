from typing import Optional, Iterator
from openai import OpenAI
from llm_core.llm_generator import LLMClient, LLMResponse, LLMType

class OpenAIClient(LLMClient):
    def generate_text(self, user_prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        try:
            model = OpenAI(api_key=self.config.api_key)

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

            response = model.chat.completions.create(model=self.config.model_name, messages=messages)

            return LLMResponse(
                content=response.choices[0].message.content,
                llm_type=LLMType.OPENAI,
                model_name=self.config.model_name
            )
        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {str(e)}")


    def generate_text_stream(self, user_prompt: str, system_prompt: Optional[str] = None) -> Iterator[str]:
        try:
            model = OpenAI(api_key=self.config.api_key)

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

            response = model.chat.completions.create(model=self.config.model_name, messages=messages, stream=True)

            for chunk in response:
                yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"OpenAI stream error: {str(e)}")