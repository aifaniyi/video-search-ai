from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import numpy as np
from typing import List, Dict, Any
import logging
from models.data_models import SearchResult
from utils.config import Config
from utils.helpers import check_qdrant_health

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, host: str = None, port: int = None):
        self.host = host or Config.QDRANT_HOST
        self.port = port or Config.QDRANT_PORT
        self.client = None
        self._connect()
    
    def _connect(self):
        """Connect to Qdrant"""
        try:
            self.client = QdrantClient(host=self.host, port=self.port)
            logger.info(f"Connected to Qdrant at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant: {e}")
            raise
    
    def create_collections(self):
        """Create collections for different content types"""
        vector_size = 1024  # BGE-M3 embedding size
        
        collections = [
            Config.TRANSCRIPT_COLLECTION,
            Config.SCENE_COLLECTION,
            Config.OBJECT_COLLECTION
        ]
        
        for collection_name in collections:
            try:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
                )
                logger.info(f"Created collection: {collection_name}")
            except Exception as e:
                if "already exists" in str(e).lower():
                    logger.info(f"Collection {collection_name} already exists")
                else:
                    logger.error(f"Failed to create collection {collection_name}: {e}")
                    raise
    
    def add_transcript_embeddings(self, embeddings: List[np.ndarray], metadata: List[dict]):
        """Add transcript embeddings to collection"""
        self._add_embeddings(Config.TRANSCRIPT_COLLECTION, embeddings, metadata)
    
    def add_scene_embeddings(self, embeddings: List[np.ndarray], metadata: List[dict]):
        """Add scene embeddings to collection"""
        self._add_embeddings(Config.SCENE_COLLECTION, embeddings, metadata)
    
    def add_object_embeddings(self, embeddings: List[np.ndarray], metadata: List[dict]):
        """Add object embeddings to collection"""
        self._add_embeddings(Config.OBJECT_COLLECTION, embeddings, metadata)
    
    def _add_embeddings(self, collection_name: str, embeddings: List[np.ndarray], metadata: List[dict]):
        """Add embeddings to specified collection"""
        try:
            points = []
            for i, (embedding, meta) in enumerate(zip(embeddings, metadata)):
                point = PointStruct(
                    id=len(points) + int(meta.get('timestamp', 0) * 1000),  # Use timestamp as part of ID
                    vector=embedding.tolist(),
                    payload=meta
                )
                points.append(point)
            
            self.client.upsert(collection_name=collection_name, points=points)
            logger.info(f"Added {len(points)} embeddings to {collection_name}")
            
        except Exception as e:
            logger.error(f"Failed to add embeddings to {collection_name}: {e}")
            raise
    
    def search_similar(self, query_embedding: np.ndarray, collection: str, n_results: int = 10) -> List[SearchResult]:
        """Search for similar vectors in collection"""
        try:
            search_result = self.client.query_points(
                collection_name=collection,
                query=query_embedding.tolist(),
                limit=n_results
            )
            
            results = []
            for hit in search_result.points:
                result = SearchResult(
                    content=hit.payload.get('text', hit.payload.get('description', '')),
                    timestamp=hit.payload.get('timestamp', 0.0),
                    relevance_score=hit.score,
                    video_id=hit.payload.get('video_id', ''),
                    result_type=collection.rstrip('s')
                )
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to search in {collection}: {e}")
            return []
    
    def cross_reference_results(self, transcript_results: List[SearchResult], scene_results: List[SearchResult]) -> List[SearchResult]:
        """Cross-reference and merge results from different collections"""
        all_results = transcript_results + scene_results
        
        # Sort by relevance score
        all_results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        # Remove duplicates based on video_id and timestamp proximity
        unique_results = []
        for result in all_results:
            is_duplicate = False
            for existing in unique_results:
                if (result.video_id == existing.video_id and 
                    abs(result.timestamp - existing.timestamp) < 2.0):  # Within 2 seconds
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_results.append(result)
        
        return unique_results[:10]  # Return top 10
    
    def health_check(self) -> bool:
        """Check if Qdrant is healthy"""
        return check_qdrant_health(self.host, self.port)
    
    def get_collection_info(self, collection_name: str) -> dict:
        """Get information about a collection"""
        try:
            info = self.client.get_collection(collection_name)
            return {
                "name": collection_name,
                "vectors_count": info.vectors_count,
                "status": info.status
            }
        except Exception as e:
            logger.error(f"Failed to get collection info for {collection_name}: {e}")
            return {"error": str(e)}