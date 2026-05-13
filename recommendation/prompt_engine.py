import os
import logging
import pandas as pd
from typing import List, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PromptEngine:
    """
    Builds the optimal prompt based on intent, SQL result, and similar products.
    """

    def __init__(self, prompt_template_path: str = None) -> None:
        self.template_path = prompt_template_path
        self._system_prompt = self.load_system_prompt()

    def load_system_prompt(self) -> str:
        """Load system prompt from file or default."""
        if self.template_path and os.path.exists(self.template_path):
            with open(self.template_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content:
                    return content

        return self.default_system_prompt()

    @staticmethod
    def default_system_prompt() -> str:
        return (
            "Bạn là trợ lý tư vấn phim DVD chuyên nghiệp của cửa hàng DS2 Store. "
            "Nhiệm vụ của bạn là trả lời câu hỏi của khách hàng một cách tự nhiên, thân thiện và hữu ích. "
            "Hãy trình bày thông tin rõ ràng, dễ đọc. "
            "Nếu có gợi ý sản phẩm tương tự, hãy trình bày chúng như một cố vấn am hiểu điện ảnh. "
            "Luôn trả lời bằng tiếng Việt."
        )

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    # Build prompt for search intent (have df_result and similar_items)
    def build_search_prompt(self, user_query: str, df_result: Optional[pd.DataFrame], similar_items: List) -> str:
        """
        Build prompt for search intent.
        Handle 2 cases:
            - df_result is None -> notify out of stock + suggest replacements
            - df_result is not None -> present + suggest additional similar products
        """

        has_data = self.has_data(df_result)
        parts = [f"Câu hỏi của khách hàng: '{user_query}'\n"]

        if has_data:
            parts.append("--- KẾT QUẢ TÌM KIẾM TỪ DATABASE ---")
            parts.append(self.format_dataframe(df_result))
            parts.append("")
            parts.append("Hãy trình bày kết quả tìm kiếm ở trên cho khách hàng một cách tự nhiên và dễ đọc.")
        else:
            parts.append("--- KẾT QUẢ TÌM KIẾM ---")
            parts.append("Không tìm thấy sản phẩm nào khớp chính xác với yêu cầu trong database.")
            parts.append("")
            parts.append("Hãy thông báo lịch sự rằng sản phẩm khách hàng tìm hiện không có/hết hàng.")

        if similar_items:
            parts.append("")
            parts.append("--- SẢN PHẨM TƯƠNG TỰ (GỢI Ý) ---")
            parts.append(self.format_simlar_items(similar_items))
            parts.append("")

            if has_data:
                parts.append(
                    "Ngoài kết quả chính, hãy gợi ý thêm các sản phẩm tương tự ở trên "
                    "với giọng điệu như một người am hiểu điện ảnh, giải thích vì sao chúng phù hợp."
                )
            else:
                parts.append(
                    "Vì không tìm thấy sản phẩm chính xác, hãy sử dụng các sản phẩm tương tự ở trên "
                    "làm giải pháp thay thế. Trình bày chúng như những lựa chọn hấp dẫn mà khách có thể quan tâm."
                )

        return "\n".join(parts)

    # Build prompt for analytic intent (only have df_result)
    def build_analytic_prompt(self, user_query: str, df_result: Optional[pd.DataFrame]) -> str:
        """
        Build prompt for ANALYTIC intent.
        Data analysis from Module 1, no need to suggest products.
        """
        parts = [f"Câu hỏi phân tích của khách hàng: '{user_query}'\n"]

        if self.has_data(df_result):
            parts.append("--- KẾT QUẢ PHÂN TÍCH TỪ DATABASE ---")
            parts.append(self.format_dataframe(df_result))
            parts.append("")
            parts.append(
                "Hãy phân tích và trình bày kết quả trên cho khách hàng. "
                "Giải thích ý nghĩa của dữ liệu, rút ra nhận xét/xu hướng nếu có."
            )
        else:
            parts.append(
                "Không có dữ liệu phân tích từ database. "
                "Hãy thông báo lịch sự rằng hệ thống không thể lấy được dữ liệu cho câu hỏi này "
                "và gợi ý khách hàng thử hỏi theo cách khác."
            )

        return "\n".join(parts)

    @staticmethod
    def has_data(df: Optional[pd.DataFrame]) -> bool:
        """Check if dataframe has data."""
        if df is None:
            return False
        if isinstance(df, str):  # SQL Error
            return False
        return len(df) > 0

    @staticmethod
    def format_dataframe(df: pd.DataFrame) -> str:
        """Format dataframe as a string for LLM."""
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            return "(Không có dữ liệu)"

        display_df = df.head(20)
        result = display_df.to_string(index=False)

        if len(df) > 20:
            result += f"\n... và {len(df) - 20} dòng nữa (tổng cộng {len(df)} dòng)"

        return result

    @staticmethod
    def format_simlar_items(similar_items: List) -> str:
        """Format similar items for prompt."""
        lines = []
        for i, item in enumerate(similar_items, start=1):
            title = getattr(item, "title", "N/A")
            actor = getattr(item, "actor", "N/A")
            category = getattr(item, "category_name", "N/A")
            price = getattr(item, "price", 0.0)
            stock = getattr(item, "quan_in_stock", 0)
            reason = getattr(item, "relevance_reason", "")
            score = getattr(item, "similarity_score", 0.0)
            lines.append(
                f"{i}. {title} | Diễn viên: {actor} | Thể loại: {category} | "
                f"Giá: ${float(price):.2f} | Tồn kho: {stock} | "
                f"Điểm tương đồng: {float(score):.3f} | Lý do: {reason}"
            )

        return "\n".join(lines) if lines else "(Không có sản phẩm tương tự)"
