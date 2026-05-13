import os
import re
from typing import Literal
from llm_core.llm_generator import LLMGenerator, LLMConfig

class InsightReader:
    """
    Read the intention (intent) from the user's question.
    Return: 'SEARCH' or 'ANALYTIC'
    """
    
    def __init__(self, llm_config: LLMConfig, prompt_path: str = None) -> None:
        self.llm = LLMGenerator(llm_config)

        if prompt_path is None:
            prompt_path = os.path.join("insight_intention", "prompt.txt")

        self.prompt_template = self.load_prompt(prompt_path)

    @staticmethod
    def load_prompt(path: str) -> str:
        with open(path, 'r', encoding='utf-8') as f:
            return f.read().strip()

    def classify(self, user_query: str) -> Literal['SEARCH', 'ANALYTIC']:
        """
        Classify intent from user query.
        Rule-first strategy:
          1) deterministic keyword rules
          2) fallback to LLM for ambiguous cases
        """
        rule_intent = self._rule_based_intent(user_query)
        if rule_intent is not None:
            return rule_intent

        prompt = self.prompt_template.replace("{user_query}", user_query)
        response = self.llm.generate_text(user_prompt=prompt)
        result = response.content.strip().upper()

        if "ANALYTIC" in result:
            return "ANALYTIC"
        if "SEARCH" in result:
            return "SEARCH"

        print(f"Unknown intent: {result}, falling back to SEARCH")
        return "SEARCH"

    @staticmethod
    def _rule_based_intent(user_query: str) -> Literal['SEARCH', 'ANALYTIC'] | None:
        q = user_query.lower().strip()

        analytic_patterns = [
            r"\bbao nhiêu\b",
            r"\btổng\b",
            r"\btrung bình\b",
            r"\bdoanh thu\b",
            r"\btop\b",
            r"\bcao nhất\b",
            r"\bthấp nhất\b",
            r"\bđếm\b",
            r"\bthống kê\b",
            r"\bso sánh\b",
            r"\bxu hướng\b",
        ]

        search_patterns = [
            r"\btìm\b",
            r"\bgợi ý\b",
            r"\bđề xuất\b",
            r"\bphim\b",
            r"\bthể loại\b",
            r"\bdiễn viên\b",
            r"\bcó giá\b",
            r"\bdưới\b",
            r"\btrên\b",
        ]

        analytic_score = sum(1 for p in analytic_patterns if re.search(p, q))
        search_score = sum(1 for p in search_patterns if re.search(p, q))

        if analytic_score >= 2 and analytic_score > search_score:
            return "ANALYTIC"
        if search_score >= 2 and search_score >= analytic_score:
            return "SEARCH"
        return None
