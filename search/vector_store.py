import os
import uuid
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Document, PointStruct
from search.rerank import rerank_results_from_db

# Load environment variables
load_dotenv()

class BaseVectorStore(ABC):
    """Abstract base class for Vector Store."""

    @abstractmethod
    def add(self, metadata_list: List[Dict[str, Any]]) -> None:
        pass

    @abstractmethod
    def search(self, query: str) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pass

    @abstractmethod
    def ensure_ready(self) -> None:
        pass

    @property
    @abstractmethod
    def size(self) -> int:
        pass


class QdrantVectorStore(BaseVectorStore):
    """
    Qdrant-based Vector Store (Qdrant Cloud/Cluster).
    Connect via QDRANT_URL + QDRANT_API_KEY in environment variables.
    """

    def __init__(self, dimension: int, collection_name: str = "sql_recommendation", 
                top_k_dense: int = 50, top_k_sparse: int = 50, top_k_search: int = 30, top_k_rerank: int = 5):
        self._dimension = dimension
        self._collection_name = collection_name
        self._top_k_dense = top_k_dense
        self._top_k_sparse = top_k_sparse
        self._top_k_search = top_k_search
        self._top_k_rerank = top_k_rerank

        self.dense_model = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
        self.bm25_model = "qdrant/bm25"

        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")
        openai_api_key = os.getenv("OPENAI_API_KEY")

        if not qdrant_url:
            raise ValueError("Missing QDRANT_URL in .env")

        if not qdrant_api_key:
            raise ValueError("Missing QDRANT_API_KEY in .env")

        if not openai_api_key:
            raise ValueError("Missing OPENAI_API_KEY in .env")

        self._openai = OpenAI(api_key=openai_api_key)
        self._client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key, cloud_inference=True, timeout=30)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(collection_name=self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config={
                    "dense_text": models.VectorParams(
                        size=self._dimension,
                        distance=models.Distance.COSINE
                    ),
                },
                sparse_vectors_config={
                    "bm25_text": models.SparseVectorParams(
                        modifier=models.Modifier.IDF
                    )
                }
            )

    def add(self, metadata_list: List[Dict[str, Any]]) -> None:
        if not metadata_list:
            return

        points = []
        texts = [item.get("document_text", "") for item in metadata_list]

        # Embed texts
        batch_size = 128
        dense_vectors = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            response = self._openai.embeddings.create(input=batch_texts, model=self.dense_model)
            dense_vectors.extend([item.embedding for item in response.data])

        for metadata, dense_vec in zip(metadata_list, dense_vectors):
            points.append(
                PointStruct(
                    id=uuid.uuid4().hex,
                    payload=metadata,
                    vector={
                        "dense_text": dense_vec,
                        "bm25_text": Document(
                            text=metadata.get("document_text", ""),
                            model=self.bm25_model,
                        ),
                    },
                )
            )

        self._client.upload_points(collection_name=self._collection_name, points=points, batch_size=64, wait=True)

    def search(self, query: str) -> List[Dict[str, Any]]:
        if self.size == 0:
            return []

        dense_query = self._openai.embeddings.create(
            input=[query], model=self.dense_model
        ).data[0].embedding

        response = self._client.query_points(
            collection_name=self._collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using="dense_text",
                    limit=self._top_k_dense,
                ),
                models.Prefetch(
                    query=models.Document(
                        text=query,
                        model=self.bm25_model,
                    ),
                    using="bm25_text",
                    limit=self._top_k_sparse,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=self._top_k_search,
            with_payload=True,
        )

        hits = response.points

        results = []
        for hit in hits:
            payload = dict(hit.payload or {})
            payload["rrf_score"] = float(hit.score)
            payload["similarity_score"] = float(hit.score)
            results.append(payload)

        return results

    def rerank(self, query: str, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return rerank_results_from_db(query, results, top_n=self._top_k_rerank)

    def ensure_ready(self) -> None:
        """Ensure collection cloud exists and is ready for querying."""
        self._ensure_collection()

    @property
    def size(self) -> int:
        info = self._client.get_collection(collection_name=self._collection_name)
        return int(info.points_count or 0)


class SearchEngine:
    """
    Facade for Vector Store.
    Default uses Qdrant, can inject other store via constructor.
    """

    def __init__(self, dimension: int, store: Optional[BaseVectorStore] = None,
                top_k_dense: int = 50, top_k_sparse: int = 50, top_k_search: int = 30, top_k_rerank: int = 5):
        self._top_k_dense = top_k_dense
        self._top_k_sparse = top_k_sparse
        self._top_k_search = top_k_search
        self._top_k_rerank = top_k_rerank
        if store is not None:
            self._store = store
        else:
            self._store = QdrantVectorStore(dimension, top_k_dense=self._top_k_dense, top_k_sparse=self._top_k_sparse, top_k_search=self._top_k_search, top_k_rerank=self._top_k_rerank)

    def add_documents(self, metadata_list: List[Dict[str, Any]]) -> None:
        self._store.add(metadata_list)

    def search(self, query: str, top_k_rerank: Optional[int] = None) -> List[Dict[str, Any]]:
        db_results = self._store.search(query)
        reranked = self._store.rerank(query, db_results)
        if top_k_rerank is not None:
            return reranked[:top_k_rerank]
        return reranked
        
    def ensure_ready(self) -> None:
        self._store.ensure_ready()

    @property
    def size(self) -> int:
        return self._store.size
