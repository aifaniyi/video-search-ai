import hashlib
import logging
from pathlib import Path
from typing import List, Optional
import subprocess

def setup_logging(level: str = "INFO") -> logging.Logger:
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def generate_video_id(file_path: str) -> str:
    """Generate unique ID for video file"""
    return hashlib.md5(file_path.encode()).hexdigest()

def validate_video_file(file_path: str) -> bool:
    """Check if file exists and is a valid video format"""
    path = Path(file_path)
    if not path.exists():
        return False
    
    valid_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv'}
    return path.suffix.lower() in valid_extensions

def run_docker_command(command: List[str]) -> bool:
    """Execute Docker command and return success status"""
    try:
        result = subprocess.run(command, capture_output=True, text=True)
        return result.returncode == 0
    except Exception:
        return False

def check_qdrant_health(host: str = "localhost", port: int = 6333) -> bool:
    """Check if Qdrant is running and healthy"""
    try:
        import requests
        response = requests.get(f"http://{host}:{port}/health", timeout=5)
        return response.status_code == 200
    except Exception:
        return False