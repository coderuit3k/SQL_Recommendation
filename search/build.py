import os
import logging
from search.manager import SearchManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    db_path = "db2/ds2.db"

    if not os.path.exists(db_path):
        logger.error(f"Database not found: {db_path}")
        return

    logger.info("=" * 50)
    logger.info("  BUILD QDRANT INDEX — DS2 Product Database")
    logger.info("=" * 50)

    search_manager = SearchManager()
    search_manager.build_index_from_db(db_path)

    logger.info(f"\nBuild successfully!")
    logger.info(f"Total vectors: {search_manager._search_engine.size}")

    # Quick test
    logger.info("\n--- Quick Search Test ---")
    results = search_manager.retrieve("Action movie", top_k=3)
    for item in results:
        logger.info(f"   🎬 {item.title} ({item.category_name}) - ${item.price:.2f} [score={item.similarity_score:.3f}]")


if __name__ == "__main__":
    main()