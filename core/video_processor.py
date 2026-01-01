import ffmpeg
import cv2
from pathlib import Path
from typing import List, Tuple
from datetime import datetime
import logging
from models.data_models import VideoMetadata
from utils.helpers import generate_video_id, validate_video_file
from utils.config import Config

logger = logging.getLogger(__name__)

class VideoProcessor:
    """
    VideoProcessor handles video processing tasks such as metadata extraction,
    audio extraction, keyframe extraction, and scene detection.
    It uses ffmpeg for video/audio processing and OpenCV for frame analysis.
    """
    def __init__(self):
        self.temp_dir = Config.TEMP_DIR
        
    def extract_metadata(self, video_path: str) -> VideoMetadata:
        """Extract video metadata using ffmpeg"""
        if not validate_video_file(video_path):
            raise ValueError(f"Invalid video file: {video_path}")
        
        try:
            probe = ffmpeg.probe(video_path)
            video_stream = next(s for s in probe['streams'] if s['codec_type'] == 'video')
            
            return VideoMetadata(
                file_path=video_path,
                duration=float(probe['format']['duration']),
                format=probe['format']['format_name'],
                width=int(video_stream['width']),
                height=int(video_stream['height']),
                fps=eval(video_stream['r_frame_rate']),
                file_size=int(probe['format']['size']),
                created_at=datetime.now()
            )
        except Exception as e:
            logger.error(f"Failed to extract metadata from {video_path}: {e}")
            raise
    
    def extract_audio(self, video_path: str) -> str:
        """Extract audio from video file"""
        video_id = generate_video_id(video_path)
        audio_path = self.temp_dir / f"{video_id}.wav"
        
        try:
            (
                ffmpeg
                .input(video_path)
                .output(str(audio_path), acodec='pcm_s16le', ac=1, ar='16000')
                .overwrite_output()
                .run(quiet=True)
            )
            return str(audio_path)
        except Exception as e:
            logger.error(f"Failed to extract audio from {video_path}: {e}")
            raise
    
    def extract_keyframes(self, video_path: str, interval: float = None) -> List[str]:
        """
        Extract keyframes at specified intervals.
        Keyframes are video frames captured every 'interval' seconds.
        If interval is None, use default from Config.KEYFRAME_INTERVAL.
        All keyframes are saved in a temporary directory.
        A list of file paths to the extracted keyframes is returned.
        """
        if interval is None:
            interval = Config.KEYFRAME_INTERVAL
            
        video_id = generate_video_id(video_path)
        keyframes_dir = self.temp_dir / f"{video_id}_keyframes"
        keyframes_dir.mkdir(exist_ok=True)
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = int(fps * interval)
        
        keyframe_paths = []
        frame_count = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % frame_interval == 0:
                    timestamp = frame_count / fps
                    keyframe_path = keyframes_dir / f"frame_{timestamp:.2f}.jpg"
                    cv2.imwrite(str(keyframe_path), frame)
                    keyframe_paths.append(str(keyframe_path))
                
                frame_count += 1
        finally:
            cap.release()
        
        return keyframe_paths
    
    # def detect_scenes(self, video_path: str) -> List[Tuple[float, float]]:
    #     """Detect scene boundaries using basic threshold method"""
    #     cap = cv2.VideoCapture(video_path)
    #     fps = cap.get(cv2.CAP_PROP_FPS)
        
    #     scenes = [(0.0, 0.0)]  # Start with first scene
    #     prev_frame = None
    #     frame_count = 0
    #     threshold = 30.0  # Scene change threshold
        
    #     try:
    #         while True:
    #             ret, frame = cap.read()
    #             if not ret:
    #                 break
                
    #             if prev_frame is not None:
    #                 # Calculate frame difference
    #                 diff = cv2.absdiff(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
    #                                  cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY))
    #                 mean_diff = diff.mean()
                    
    #                 if mean_diff > threshold:
    #                     timestamp = frame_count / fps
    #                     # End previous scene and start new one
    #                     scenes[-1] = (scenes[-1][0], timestamp)
    #                     scenes.append((timestamp, 0.0))
                
    #             prev_frame = frame
    #             frame_count += 1
    #     finally:
    #         cap.release()
        
    #     # Close last scene
    #     if scenes:
    #         total_duration = frame_count / fps
    #         scenes[-1] = (scenes[-1][0], total_duration)
        
    #     return scenes