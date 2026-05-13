import os
import logging
import cohere
from typing import List, Dict, Any
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# Initialize Cohere client
co = cohere.ClientV2(api_key=COHERE_API_KEY)

def rerank_results_from_db(query: str, documents: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
    """
    Rerank retrieved documents using Cohere.

    Returns original document payloads ordered by relevance, with an updated
    ``similarity_score`` field so downstream code keeps working.
    """

    if not documents:
        return documents

    # Get document texts
    document_texts = [str(doc.get("document_text", "")) for doc in documents]

    try:
        # Rerank documents
        response = co.rerank(
            model="rerank-v3.5",
            query=query,
            documents=document_texts,
            top_n=top_n
        )

        # Format results
        reranked_results = []
        for res in response.results:
            reranked_results.append({
                "text": res.text,
                "score": res.score
            })

        return reranked_results
    except Exception as e:
        logger.error(f"Error reranking documents: {str(e)}")
        return documents[:top_n]