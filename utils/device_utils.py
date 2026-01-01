import torch
import logging

logger = logging.getLogger(__name__)

def get_device():
    """Get the best available device for the current platform"""
    if torch.cuda.is_available():
        device = "cuda"
        logger.info("Using CUDA GPU acceleration")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = "mps"
        logger.info("Using Apple Silicon MPS acceleration")
    else:
        device = "cpu"
        logger.info("Using CPU (no GPU acceleration)")
    
    return device

def get_dtype(device: str):
    """Get optimal data type for the device"""
    if device == "cuda":
        return torch.float16
    else:
        return torch.float32  # MPS and CPU use float32

def move_to_device(data, device: str):
    """Move data to specified device"""
    if isinstance(data, dict):
        return {k: v.to(device) if hasattr(v, 'to') else v for k, v in data.items()}
    elif hasattr(data, 'to'):
        return data.to(device)
    return data
