#!/usr/bin/env python3

import sys
from pathlib import Path
from typing import List, Dict
import logging
from models.data_models import SearchResult
from core.video_processor import VideoProcessor
from core.audio_transcriber import AudioTranscriber
from core.scene_analyzer import SceneAnalyzer
from core.object_detector import ObjectDetector
from core.embedding_generator import EmbeddingGenerator
from core.vector_store import VectorStore
from api.search_api import SearchAPI
from utils.config import Config
from utils.helpers import setup_logging, generate_video_id, validate_video_file

logger = setup_logging()

class VideoSearchPipeline:
    def __init__(self):
        self.video_processor = VideoProcessor()
        self.audio_transcriber = AudioTranscriber()
        self.scene_analyzer = SceneAnalyzer()
        self.object_detector = ObjectDetector()
        self.embedding_generator = EmbeddingGenerator()
        self.vector_store = VectorStore()
        self.search_api = SearchAPI(self.vector_store, self.embedding_generator)
        
        Config.ensure_directories()
        self._initialize_collections()
    
    def _initialize_collections(self):
        try:
            if self.vector_store.health_check():
                self.vector_store.create_collections()
                logger.info("Vector store collections initialized")
            else:
                logger.warning("Qdrant not available - start it with: cd docker && docker-compose up -d")
        except Exception as e:
            logger.error(f"Failed to initialize collections: {e}")
    
    def index_video(self, video_path: str) -> bool:
        if not validate_video_file(video_path):
            logger.error(f"Invalid video file: {video_path}")
            return False
        
        try:
            self.vector_store.create_collections()
            logger.info(f"Starting to index video: {video_path}")
            video_id = generate_video_id(video_path)
            
            metadata = self.video_processor.extract_metadata(video_path)
            logger.info(f"Extracted metadata: {metadata.duration:.2f}s, {metadata.width}x{metadata.height}")
            
            audio_path = self.video_processor.extract_audio(video_path)
            transcript_segments = self.audio_transcriber.transcribe(audio_path)
            logger.info(f"Transcribed {len(transcript_segments)} segments")
            
            keyframe_paths = self.video_processor.extract_keyframes(video_path)
            timestamps = [float(Path(kf).stem.split('_')[1]) for kf in keyframe_paths]
            scene_descriptions = self.scene_analyzer.analyze_batch(keyframe_paths, timestamps)
            logger.info(f"Analyzed {len(scene_descriptions)} scenes")
            
            object_detections = self.object_detector.detect_batch(keyframe_paths, timestamps)
            logger.info(f"Detected objects in {len(object_detections)} frames")
            
            self._store_transcript_embeddings(transcript_segments)
            self._store_scene_embeddings(scene_descriptions)
            self._store_object_embeddings(object_detections)
            
            logger.info(f"Successfully indexed video: {video_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to index video {video_path}: {e}")
            return False
    
    def _store_transcript_embeddings(self, segments):
        texts = [seg.text for seg in segments]
        embeddings = self.embedding_generator.generate_batch_embeddings(texts)
        metadata = [{'text': seg.text, 'timestamp': seg.start_time, 'video_id': seg.video_id, 'confidence': seg.confidence} for seg in segments]
        self.vector_store.add_transcript_embeddings(embeddings, metadata)
    
    def _store_scene_embeddings(self, descriptions):
        texts = [desc.description for desc in descriptions]
        embeddings = self.embedding_generator.generate_batch_embeddings(texts)
        metadata = [{'description': desc.description, 'timestamp': desc.timestamp, 'video_id': desc.video_id, 'keyframe_path': desc.keyframe_path} for desc in descriptions]
        self.vector_store.add_scene_embeddings(embeddings, metadata)
    
    def _store_object_embeddings(self, detections):
        texts = []
        metadata = []
        for det in detections:
            if det.objects:
                object_text = ", ".join(det.objects)
                texts.append(f"Objects: {object_text}")
                metadata.append({'description': object_text, 'timestamp': det.timestamp, 'video_id': det.video_id, 'objects': det.objects, 'confidence_scores': det.confidence_scores})
        if texts:
            embeddings = self.embedding_generator.generate_batch_embeddings(texts)
            self.vector_store.add_object_embeddings(embeddings, metadata)
    
    def search_videos(self, query: str) -> List[SearchResult]:
        return self.search_api.search(query)
    
    def health_check(self) -> dict:
        deps = Config.validate_dependencies()
        return {
            'dependencies': deps,
            'qdrant_running': self.vector_store.health_check(),
            'collections': {
                'transcripts': self.vector_store.get_collection_info(Config.TRANSCRIPT_COLLECTION),
                'scenes': self.vector_store.get_collection_info(Config.SCENE_COLLECTION),
                'objects': self.vector_store.get_collection_info(Config.OBJECT_COLLECTION)
            }
        }

def main():
    pipeline = VideoSearchPipeline()
    
    if len(sys.argv) < 2:
        print("Video Search System")
        print("Commands:")
        print("  python pipeline.py index <video_path>     - Index a video")
        print("  python pipeline.py search '<query>'       - Search videos")
        print("  python pipeline.py status                 - Show system status")
        print("")
        print("Qdrant Management (use Docker Compose):")
        print("  cd docker && docker-compose up -d         - Start Qdrant")
        print("  cd docker && docker-compose down          - Stop Qdrant")
        return
    
    command = sys.argv[1].lower()
    
    if command == "index" and len(sys.argv) > 2:
        video_path = sys.argv[2]
        success = pipeline.index_video(video_path)
        print(f"Video indexed successfully: {video_path}" if success else f"Failed to index: {video_path}")
        
    elif command == "search" and len(sys.argv) > 2:
        query = sys.argv[2]
        results = pipeline.search_videos(query)
        print(f"Search results for '{query}':")
        for i, result in enumerate(results, 1):
            print(f"{i}. [{result.result_type}] {result.content[:100]}...")
            print(f"   Video: {result.video_id}, Time: {result.timestamp:.2f}s, Score: {result.relevance_score:.3f}")
            
    elif command == "status":
        health = pipeline.health_check()
        print(f"System Health: {health}")
    
    else:
        print(f"Unknown command: {command}")

if __name__ == "__main__":
    main()
