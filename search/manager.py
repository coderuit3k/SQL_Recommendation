import logging
import sqlite3
from dataclasses import dataclass
from typing import List, Optional
from search.vector_store import SearchEngine

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class ProductContext:
    """
    Data contract for each similar product found.
    """
    prod_id: int
    title: str
    actor: str
    category_name: str
    price: float
    quan_in_stock: int
    similarity_score: float = 0.0
    relevance_reason: str = ""  # "Same category", "Same actor", etc.


class SearchManager:
    """
    Coordinate Search Pipeline.

    Usage:
        search_manager = SearchManager()
        # Load data initially:
        search_manager.build_index_from_db("db2/ds2.db")
        # Ensure cloud collection is ready:
        search_manager.ensure_index()
        # Find similar products:
        results = search_manager.retrieve("action movie")
    """

    def __init__(
        self,
        top_k: int = 5,
        vector_dimension: int = 1536,
    ):
        self._top_k = top_k
        self._vector_dimension = vector_dimension
        self._search_engine: Optional[SearchEngine] = None

    # =====================================================================
    # PUBLIC API
    # =====================================================================

    def build_index_from_db(self, db_path: str = "db2/ds2.db") -> None:
        """
        Export product data from SQLite → Create embeddings → Upsert into Qdrant.
        Only need to run once, then use load_index().
        """
        logger.info("[SearchManager] Exporting product data from SQLite...")

        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Query JOIN products + categories + inventory
        query = """
            SELECT
                p.prod_id,
                p.title,
                p.actor,
                c.categoryname,
                p.category,
                p.price,
                p.special,
                COALESCE(i.quan_in_stock, 0) AS quan_in_stock,
                COALESCE(i.sales, 0) AS sales
            FROM products p
            LEFT JOIN categories c ON p.category = c.category
            LEFT JOIN inventory i ON p.prod_id = i.prod_id
        """
        cursor.execute(query)
        rows = cursor.fetchall()
        conn.close()

        logger.info(f"[SearchManager] Found {len(rows)} products. Creating embeddings...")

        # Create document text to embed — combine title + actor + category
        metadata_list = []

        for row in rows:
            prod_id, title, actor, cat_name, cat_id, price, special, stock, sales = row
            cat_name = cat_name or "Unknown"
            actor = actor or "Unknown"
            title = title or "Unknown"

            # Composite text cho hybrid retrieval: title + actor + category + business attributes
            price_value = float(price) if price else 0.0
            if price_value < 10:
                price_band = "giá rẻ"
            elif price_value < 20:
                price_band = "giá trung bình"
            else:
                price_band = "giá cao"

            stock_status = "còn hàng" if (stock or 0) > 0 else "hết hàng"
            special_label = "đặc biệt" if int(special or 0) == 1 else "thường"
            sales_band = "bán chạy" if (sales or 0) >= 100 else "bán bình thường"

            doc_text = (
                f"Tiêu đề: {title} | Diễn viên: {actor} | Thể loại: {cat_name} | "
                f"Mức giá: {price_band} | Trạng thái kho: {stock_status} | "
                f"Loại sản phẩm: {special_label} | Hiệu suất bán: {sales_band}"
            )

            metadata_list.append({
                "prod_id": prod_id,
                "title": title,
                "actor": actor,
                "category_name": cat_name,
                "category_id": cat_id,
                "price": float(price) if price else 0.0,
                "special": special,
                "quan_in_stock": stock,
                "sales": sales,
                "document_text": doc_text,
            })

        # Initialize Vector Store and upsert data
        self._search_engine = SearchEngine(
            dimension=self._vector_dimension
        )
        self._search_engine.add_documents(metadata_list)

        logger.info(f"[SearchManager] Index built successfully on Qdrant Cloud! Total vectors: {self._search_engine.size}")

    def load_index(self) -> None:
        """Backward-compatible alias for cloud-only flow."""
        if self._search_engine is None:
                self._search_engine = SearchEngine(
                dimension=self._vector_dimension
            )
        self._search_engine.ensure_ready()

    def is_index_ready(self) -> bool:
        """Check if index is ready."""
        return (
            self._search_engine is not None
            and self._search_engine.size > 0
        )

    def ensure_index(self, db_path: str = "db2/ds2.db") -> None:
        """Automatically connect collection or build data into Qdrant if empty."""
        if self._search_engine is None:
            self._search_engine = SearchEngine(
                dimension=self._vector_dimension
            )
        self._search_engine.ensure_ready()

        if not self.is_index_ready():
            logger.warning("[SearchManager] Qdrant collection is empty, building from database...")
            self.build_index_from_db(db_path)

    def retrieve(self, user_query: str, top_k: Optional[int] = None) -> List[ProductContext]:
        """
        Receive user_query → Embed → Search -> Rerank → Return List[ProductContext].

        Args:
            user_query: User query/search keyword.
            top_k: Number of results to return (default use init value).

        Returns:
            List[ProductContext] containing similar products.
        """
        if not self.is_index_ready():
            logger.warning("[SearchManager] WARNING: Vector index is not ready!")
            return []

        k = top_k or self._top_k

        # Search + rerank (handled inside SearchEngine.search)
        reranked_results = self._search_engine.search(user_query, top_k_rerank=k)

        # Convert to ProductContext + Determine relevance_reason
        product_contexts = []
        for result in reranked_results:
            reason = self._determine_relevance_reason(user_query, result)

            ctx = ProductContext(
                prod_id=result.get("prod_id", 0),
                title=result.get("title", "N/A"),
                actor=result.get("actor", "N/A"),
                category_name=result.get("category_name", "N/A"),
                price=result.get("price", 0.0),
                quan_in_stock=result.get("quan_in_stock", 0),
                similarity_score=result.get("similarity_score", 0.0),
                relevance_reason=reason,
            )
            product_contexts.append(ctx)

        return product_contexts

    # =====================================================================
    # PRIVATE HELPERS
    # =====================================================================

    def _determine_relevance_reason(self, query: str, metadata: dict) -> str:
        """
        Determine the reason why this product is related to the query.
        Based on simple keyword matching + metadata.
        """
        query_lower = query.lower()
        title = (metadata.get("title") or "").lower()
        actor = (metadata.get("actor") or "").lower()
        category = (metadata.get("category_name") or "").lower()

        reasons = []

        # Check match by movie name
        query_words = set(query_lower.split())
        title_words = set(title.split())
        if query_words & title_words:
            reasons.append("Tên phim trùng khớp")

        # Check match by actor
        if any(word in actor for word in query_words if len(word) > 2):
            reasons.append("Cùng diễn viên")

        # Check match by category
        if any(word in category for word in query_words if len(word) > 2):
            reasons.append("Cùng thể loại")

        if not reasons:
            reasons.append("Nội dung tương tự")

        return " | ".join(reasons)