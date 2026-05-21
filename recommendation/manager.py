import pandas as pd
from typing import List, Optional, Iterator
from llm_core.llm_generator import LLMGenerator, LLMConfig
from recommendation.prompt_engine import PromptEngine


class Manager:
    def __init__(self, llm_config: LLMConfig, prompt_template_path: str = None) -> None:
        self.llm = LLMGenerator(llm_config)
        self.prompt_engine = PromptEngine(prompt_template_path)

    def _fallback_summary(self, df_result: Optional[pd.DataFrame], similar_items: List = None) -> str:
        similar_items = similar_items or []
        parts = []

        if self.prompt_engine.has_data(df_result):
            parts.append(f"I found {len(df_result)} results that match your request.")
        elif similar_items:
            parts.append(f"No exact results, but I found {len(similar_items)} similar suggestions for you to consider.")
        else:
            parts.append("Currently, there are no results that match your request.")

        return " ".join(parts).strip()

    def synthesize_search_response(
        self,
        user_query: str,
        df_result: Optional[pd.DataFrame],
        similar_items: List = None,
        explanations: List[dict] = None,
    ) -> str:
        similar_items = similar_items or []
        explanations = explanations or []

        user_prompt = self.prompt_engine.build_search_explanation_prompt(
            user_query=user_query,
            df_result=df_result,
            similar_items=similar_items,
            explanation_items=explanations,
        )

        response = self.llm.generate_text(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt,
        )

        content = (response.content or "").strip()
        if content:
            return content
        return self._fallback_summary(df_result=df_result, similar_items=similar_items)

    def synthesize_analytic_response(self, user_query: str, df_result: Optional[pd.DataFrame]) -> str:
        user_prompt = self.prompt_engine.build_analytic_prompt(
            user_query=user_query,
            df_result=df_result
        )

        response = self.llm.generate_text(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt
        )

        content = (response.content or "").strip()
        if content:
            return content
        return self._fallback_summary(df_result=df_result, similar_items=[])

    def synthesize_search_response_stream(self, user_query: str, df_result: Optional[pd.DataFrame], similar_items: List = None) -> Iterator[str]:
        similar_items = similar_items or []
        user_prompt = self.prompt_engine.build_search_prompt(
            user_query=user_query,
            df_result=df_result,
            similar_items=similar_items
        )
        return self.llm.generate_text_stream(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt
        )

    def synthesize_analytic_response_stream(self, user_query: str, df_result: Optional[pd.DataFrame]) -> Iterator[str]:
        user_prompt = self.prompt_engine.build_analytic_prompt(
            user_query=user_query,
            df_result=df_result
        )
        return self.llm.generate_text_stream(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt
        )
