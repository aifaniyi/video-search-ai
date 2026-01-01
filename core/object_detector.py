from ultralytics import YOLO
from PIL import Image
import cv2
from typing import List, Tuple
import logging
from models.data_models import ObjectDetection
from utils.helpers import generate_video_id
from utils.config import Config

logger = logging.getLogger(__name__)

class ObjectDetector:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or Config.YOLO_MODEL_NAME
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load YOLO11 model"""
        try:
            self.model = YOLO(self.model_name)
            logger.info(f"Loaded YOLO model {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            raise
    
    def detect_objects(self, image_path: str, timestamp: float) -> ObjectDetection:
        """Detect objects in single image"""
        video_id = generate_video_id(image_path.split('_keyframes')[0])
        
        try:
            results = self.model(image_path, verbose=False)
            result = results[0]
            
            objects = []
            bounding_boxes = []
            confidence_scores = []
            
            if result.boxes is not None:
                for box in result.boxes:
                    # Get class name
                    class_id = int(box.cls[0])
                    class_name = self.model.names[class_id]
                    confidence = float(box.conf[0])
                    
                    # Filter by confidence threshold
                    if confidence >= Config.CONFIDENCE_THRESHOLD:
                        objects.append(class_name)
                        confidence_scores.append(confidence)
                        
                        # Get bounding box coordinates (x1, y1, x2, y2)
                        bbox = box.xyxy[0].tolist()
                        bounding_boxes.append(tuple(bbox))
            
            return ObjectDetection(
                objects=objects,
                bounding_boxes=bounding_boxes,
                timestamp=timestamp,
                confidence_scores=confidence_scores,
                video_id=video_id
            )
            
        except Exception as e:
            logger.error(f"Failed to detect objects in {image_path}: {e}")
            # Return empty detection
            return ObjectDetection(
                objects=[],
                bounding_boxes=[],
                timestamp=timestamp,
                confidence_scores=[],
                video_id=video_id
            )
    
    def detect_batch(self, image_paths: List[str], timestamps: List[float]) -> List[ObjectDetection]:
        """Detect objects in multiple images"""
        detections = []
        
        for image_path, timestamp in zip(image_paths, timestamps):
            detection = self.detect_objects(image_path, timestamp)
            detections.append(detection)
        
        return detections
    
    def filter_objects(self, detections: List[dict], confidence_threshold: float = None) -> List[dict]:
        """Filter detections by confidence threshold"""
        if confidence_threshold is None:
            confidence_threshold = Config.CONFIDENCE_THRESHOLD
        
        filtered = []
        for detection in detections:
            if detection.get('confidence', 0) >= confidence_threshold:
                filtered.append(detection)
        
        return filtered