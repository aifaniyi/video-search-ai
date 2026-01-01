from typing import List
import logging
from models.data_models import SearchResult
from core.vector_store import VectorStore
from core.embedding_generator import EmbeddingGenerator
from utils.config import Config

logger = logging.getLogger(__name__)

class SearchAPI:
    def __init__(self, vector_store: VectorStore = None, embedding_generator: EmbeddingGenerator = None):
        self.vector_store = vector_store or VectorStore()
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
    
    def search(self, query: str, search_type: str = "multimodal") -> List[SearchResult]:
        """Main search function with different search types"""
        try:
            query_embedding = self.embedding_generator.generate_text_embedding(query)
            
            if search_type == "transcript":
                return self.search_transcripts(query)
            elif search_type == "scene":
                return self.search_scenes(query)
            elif search_type == "object":
                return self.search_objects(query)
            else:  # multimodal
                transcript_results = self.vector_store.search_similar(
                    query_embedding, Config.TRANSCRIPT_COLLECTION, n_results=5
                )
                scene_results = self.vector_store.search_similar(
                    query_embedding, Config.SCENE_COLLECTION, n_results=5
                )
                
                return self.rank_results(
                    self.vector_store.cross_reference_results(transcript_results, scene_results)
                )
                
        except Exception as e:
            logger.error(f"Search failed for query '{query}': {e}")
            return []
    
    def search_transcripts(self, query: str) -> List[SearchResult]:
        """Search only in transcript collection"""
        try:
            query_embedding = self.embedding_generator.generate_text_embedding(query)
            results = self.vector_store.search_similar(
                query_embedding, Config.TRANSCRIPT_COLLECTION, n_results=10
            )
            return self.rank_results(results)
        except Exception as e:
            logger.error(f"Transcript search failed: {e}")
            return []
    
    def search_scenes(self, query: str) -> List[SearchResult]:
        """Search only in scene collection"""
        try:
            query_embedding = self.embedding_generator.generate_text_embedding(query)
            results = self.vector_store.search_similar(
                query_embedding, Config.SCENE_COLLECTION, n_results=10
            )
            return self.rank_results(results)
        except Exception as e:
            logger.error(f"Scene search failed: {e}")
            return []
    
    def search_objects(self, query: str) -> List[SearchResult]:
        """Search only in object collection"""
        try:
            query_embedding = self.embedding_generator.generate_text_embedding(query)
            results = self.vector_store.search_similar(
                query_embedding, Config.OBJECT_COLLECTION, n_results=10
            )
            return self.rank_results(results)
        except Exception as e:
            logger.error(f"Object search failed: {e}")
            return []
    
    def rank_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """Rank and filter search results"""
        # Filter by minimum relevance score
        filtered_results = [r for r in results if r.relevance_score > 0.3]
        
        # Sort by relevance score (already sorted by vector store, but ensure)
        filtered_results.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return filtered_results