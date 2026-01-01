from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch
from typing import List
import logging
from models.data_models import SceneDescription
from utils.helpers import generate_video_id
from utils.config import Config
from utils.device_utils import get_device, get_dtype, move_to_device

logger = logging.getLogger(__name__)

class SceneAnalyzer:
    def __init__(self, model_name: str = None):
        # Use BLIP base (990M) - smallest and fastest option
        self.model_name = model_name or "Salesforce/blip-image-captioning-base"
        self.model = None
        self.processor = None
        self.device = "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load BLIP model"""
        try:
            device = get_device()
            dtype = get_dtype(device)
            
            self.model = BlipForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=dtype,
                cache_dir=Config.MODELS_DIR
            )
            
            self.model = self.model.to(device)
            self.processor = BlipProcessor.from_pretrained(self.model_name, cache_dir=Config.MODELS_DIR)
            self.device = device
            
            logger.info(f"Loaded vision model {self.model_name} on {device}")
        except Exception as e:
            logger.error(f"Failed to load vision model: {e}")
            self.model = None
            self.device = "cpu"
            logger.warning("Using fallback scene description")
    
    def analyze_frame(self, image_path: str, timestamp: float) -> SceneDescription:
        """Analyze single frame and generate description"""
        video_id = generate_video_id(image_path.split('_keyframes')[0])
        
        if self.model is None:
            description = f"Scene at {timestamp:.2f}s"
        else:
            description = self._generate_description(image_path)
        
        return SceneDescription(
            description=description,
            timestamp=timestamp,
            keyframe_path=image_path,
            video_id=video_id
        )
    
    def analyze_batch(self, image_paths: List[str], timestamps: List[float]) -> List[SceneDescription]:
        """Analyze multiple frames in batch"""
        descriptions = []
        total = len(image_paths)
        
        logger.info(f"Analyzing {total} frames...")
        for idx, (image_path, timestamp) in enumerate(zip(image_paths, timestamps), 1):
            try:
                if idx % 2 == 0 or idx == total:
                    logger.info(f"Processing frame {idx}/{total}...")
                description = self.analyze_frame(image_path, timestamp)
                descriptions.append(description)
            except Exception as e:
                logger.error(f"Failed to analyze frame {image_path}: {e}")
                video_id = generate_video_id(image_path.split('_keyframes')[0])
                fallback = SceneDescription(
                    description=f"Scene at {timestamp:.2f}s",
                    timestamp=timestamp,
                    keyframe_path=image_path,
                    video_id=video_id
                )
                descriptions.append(fallback)
        
        return descriptions
    
    def _generate_description(self, image_path: str) -> str:
        """Generate description using vision model"""
        if self.model is None:
            return "Scene description unavailable"
        
        try:
            image = Image.open(image_path).convert('RGB')
            
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = move_to_device(inputs, self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=30)
            
            description = self.processor.decode(outputs[0], skip_special_tokens=True)
            return description.strip() if description else "Scene description unavailable"
            
        except Exception as e:
            logger.error(f"Failed to generate description for {image_path}: {e}")
            return "Scene description unavailable"
    
    def generate_description(self, image: Image.Image, prompt: str) -> str:
        """Generate description for PIL Image with custom prompt"""
        if self.model is None:
            return "Description unavailable"
        
        try:
            inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            inputs = move_to_device(inputs, self.device)
            
            with torch.no_grad():
                outputs = self.model.generate(**inputs, max_new_tokens=30)
            
            description = self.processor.decode(outputs[0], skip_special_tokens=True)
            return description.strip() if description else "Description unavailable"
            
        except Exception as e:
            logger.error(f"Failed to generate description: {e}")
            return "Description unavailable"
