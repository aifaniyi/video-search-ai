from faster_whisper import WhisperModel
from typing import List
import logging
from models.data_models import TranscriptSegment
from utils.helpers import generate_video_id
from utils.config import Config
from utils.device_utils import get_device

logger = logging.getLogger(__name__)

class AudioTranscriber:
    def __init__(self, model_size: str = None):
        self.model_size = model_size or Config.WHISPER_MODEL_SIZE
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load Whisper model"""
        try:
            device = get_device()
            # faster-whisper uses different device names
            whisper_device = "cuda" if device == "cuda" else "cpu"  # MPS not supported by faster-whisper
            compute_type = "float16" if device == "cuda" else "int8"
            
            self.model = WhisperModel(self.model_size, device=whisper_device, compute_type=compute_type)
            logger.info(f"Loaded Whisper model {self.model_size} on {whisper_device}")
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    def transcribe(self, audio_path: str) -> List[TranscriptSegment]:
        """Transcribe audio file with timestamps"""
        video_id = generate_video_id(audio_path)
        
        try:
            segments, info = self.model.transcribe(
                audio_path,
                beam_size=5,
                language="en",  # Auto-detect if None
                condition_on_previous_text=False
            )
            
            transcript_segments = []
            for segment in segments:
                transcript_segment = TranscriptSegment(
                    text=segment.text.strip(),
                    start_time=segment.start,
                    end_time=segment.end,
                    confidence=segment.avg_logprob,
                    video_id=video_id
                )
                transcript_segments.append(transcript_segment)
            
            logger.info(f"Transcribed {len(transcript_segments)} segments from {audio_path}")
            return transcript_segments
            
        except Exception as e:
            logger.error(f"Failed to transcribe {audio_path}: {e}")
            raise
    
    def transcribe_with_timestamps(self, audio_path: str) -> List[TranscriptSegment]:
        """Alias for transcribe method (already includes timestamps)"""
        return self.transcribe(audio_path)