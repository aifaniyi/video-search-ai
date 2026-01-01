import os
from typing import Dict, Any
from pathlib import Path

class Config:
    # Model configurations
    WHISPER_MODEL_SIZE = "large-v3"
    VISION_MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"
    YOLO_MODEL_NAME = "yolo11n.pt"
    EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
    
    # Qdrant configurations
    QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
    
    # Processing configurations
    KEYFRAME_INTERVAL = 5.0  # seconds - sample less frequently for faster processing
    CONFIDENCE_THRESHOLD = 0.5
    BATCH_SIZE = 8
    
    # Storage paths
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models_cache"
    TEMP_DIR = BASE_DIR / "temp"
    
    # Collection names
    TRANSCRIPT_COLLECTION = "transcripts"
    SCENE_COLLECTION = "scenes"
    OBJECT_COLLECTION = "objects"
    
    @classmethod
    def ensure_directories(cls):
        """Create necessary directories if they don't exist"""
        for dir_path in [cls.DATA_DIR, cls.MODELS_DIR, cls.TEMP_DIR]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate_dependencies(cls) -> Dict[str, bool]:
        """Check if required dependencies are available"""
        dependencies = {}
        try:
            import torch
            dependencies["torch"] = True
            dependencies["cuda"] = torch.cuda.is_available()
            dependencies["mps"] = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        except ImportError:
            dependencies["torch"] = False
            dependencies["cuda"] = False
            dependencies["mps"] = False
        
        try:
            import cv2
            dependencies["opencv"] = True
        except ImportError:
            dependencies["opencv"] = False
        
        try:
            import ffmpeg
            dependencies["ffmpeg"] = True
        except ImportError:
            dependencies["ffmpeg"] = False
        
        return dependencies