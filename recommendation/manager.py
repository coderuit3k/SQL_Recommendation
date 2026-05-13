import pandas as pd
from typing import List, Optional, Iterator
from llm_core.llm_generator import LLMGenerator, LLMConfig, LLMType
from recommendation.prompt_engine import PromptEngine

class Manager:
    """
    Manages Module 2: Response Synthesizer.

    Logic processing:
    - If df_result has data: Present products + suggest additional from similar_items.
    - If df_result empty/error: Notify out of stock + use similar_items as replacement.
    """

    def __init__(self, llm_config: LLMConfig, prompt_template_path: str = None) -> None:
        self.llm = LLMGenerator(llm_config)
        self.prompt_engine = PromptEngine(prompt_template_path)

    def synthesize_search_response(self, user_query: str, df_result: Optional[pd.DataFrame], similar_items: List = None) -> str:
        """
        Synthesize response for SEARCH intent.
        Args:
            user_query: str - User query
            df_result: Optional[pd.DataFrame] - Result of the SQL query
            similar_items: List - List of similar products
        Returns:
            str - Synthesized response
        """
        
        similar_items = similar_items or []

        # Build prompt
        user_prompt = self.prompt_engine.build_search_prompt(
            user_query=user_query,
            df_result=df_result,
            similar_items=similar_items
        )

        # Call LLM
        response = self.llm.generate_text(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt
        )

        return response.content.strip()

    def synthesize_analytic_response(self, user_query: str, df_result: Optional[pd.DataFrame]) -> str:
        """
        Synthesize response for ANALYTIC intent.
        Args:
            user_query: str - User query
            df_result: Optional[pd.DataFrame] - Result of the SQL query
        Returns:
            str - Synthesized response
        """
        
        # Build prompt
        user_prompt = self.prompt_engine.build_analytic_prompt(
            user_query=user_query,
            df_result=df_result
        )

        response = self.llm.generate_text(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt
        )

        return response.content.strip()

    def synthesize_search_response_stream(self, user_query: str, df_result: Optional[pd.DataFrame], similar_items: List = None) -> Iterator[str]:
        """
        Synthesize response for SEARCH intent (streamed).
        Args:
            user_query: str - User query
            df_result: Optional[pd.DataFrame] - Result of the SQL query
            similar_items: List - List of similar products
        Returns:
            Iterator[str] - Synthesized response
        """
        
        similar_items = similar_items or []

        # Build prompt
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
        """
        Synthesize response for ANALYTIC intent (streamed).
        Args:
            user_query: str - User query
            df_result: Optional[pd.DataFrame] - Result of the SQL query
        Returns:
            Iterator[str] - Synthesized response
        """
        
        # Build prompt
        user_prompt = self.prompt_engine.build_analytic_prompt(
            user_query=user_query,
            df_result=df_result
        )

        return self.llm.generate_text_stream(
            user_prompt=user_prompt,
            system_prompt=self.prompt_engine.system_prompt
        )