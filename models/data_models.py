from pydantic import BaseModel
from typing import List, Optional, Tuple
from datetime import datetime

class VideoMetadata(BaseModel):
    file_path: str
    duration: float
    format: str
    width: int
    height: int
    fps: float
    file_size: int
    created_at: datetime

class TranscriptSegment(BaseModel):
    text: str
    start_time: float
    end_time: float
    confidence: float
    video_id: str

class SceneDescription(BaseModel):
    description: str
    timestamp: float
    keyframe_path: str
    video_id: str

class ObjectDetection(BaseModel):
    objects: List[str]
    bounding_boxes: List[Tuple[float, float, float, float]]
    timestamp: float
    confidence_scores: List[float]
    video_id: str

class SearchResult(BaseModel):
    content: str
    timestamp: float
    relevance_score: float
    video_id: str
    result_type: str  # "transcript", "scene", "object"