# Video Search AI System

A local, AI-powered video search platform that enables semantic search through video content using audio transcripts, visual scene descriptions, and object detection. Built with open-source models.

## Features

- **Multi-Modal Search**: Search videos by spoken content, visual scenes, and detected objects
- **Audio Transcription**: Automatic speech-to-text with timestamps using Whisper
- **Scene Analysis**: AI-generated descriptions of video scenes using BLIP
- **Object Detection**: Real-time object identification using YOLO11
- **Vector Search**: Semantic similarity search using BGE-M3 embeddings and Qdrant
- **Modular Architecture**: Clean separation of concerns with replaceable components

## Workflows

### Video Indexing Workflow

```mermaid
graph TB
    A[Video File] --> B[Video Processor]
    B --> C[Audio Extraction]
    B --> D[Keyframe Extraction]
    
    C --> E[Whisper Transcription]
    E --> F[Transcript Segments]
    
    D --> G[BLIP Scene Analysis]
    D --> H[YOLO11 Object Detection]
    
    G --> I[Scene Descriptions]
    H --> J[Detected Objects]
    
    F --> K[BGE-M3 Embeddings]
    I --> K
    J --> K
    
    K --> L[Qdrant Vector Store]
    L --> M[Indexed Video]
```

### Search Workflow

```mermaid
graph TB
    A[Search Query] --> B[BGE-M3 Embeddings]
    B --> C[Query Vector]
    
    C --> D[Qdrant Search]
    D --> E[Transcript Collection]
    D --> F[Scene Collection]
    D --> G[Object Collection]
    
    E --> H[Similarity Scores]
    F --> H
    G --> H
    
    H --> I[Rank & Merge Results]
    I --> J[Search Results with Timestamps]
```

## Architecture

```
video_search/
├── core/              # Core processing modules
│   ├── video_processor.py      # Video/audio extraction
│   ├── audio_transcriber.py    # Whisper transcription
│   ├── scene_analyzer.py       # BLIP scene description
│   ├── object_detector.py      # YOLO11 object detection
│   ├── embedding_generator.py  # BGE-M3 embeddings
│   └── vector_store.py         # Qdrant vector database
├── models/            # Pydantic data models
├── api/               # Search API
├── utils/             # Configuration and helpers
├── docker/            # Qdrant Docker setup
└── pipeline.py        # Main orchestration
```

## Technology Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Audio Transcription | faster-whisper (Large-v3) | Speech-to-text with timestamps |
| Scene Description | BLIP (990M) | Image captioning |
| Object Detection | YOLO11n | Real-time object detection |
| Embeddings | BGE-M3 | Semantic vector generation |
| Vector Database | Qdrant | Similarity search |
| Video Processing | FFmpeg + OpenCV | Frame extraction |

## Requirements

### System Requirements
- **Python**: 3.9-3.11 (3.10 recommended)
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: Optional but recommended
  - NVIDIA GPU with CUDA (8GB+ VRAM)
  - Apple Silicon (M1/M2/M3) with MPS
  - CPU fallback available
- **Storage**: 10GB+ for models and video data
- **Docker**: For Qdrant vector database

### Supported Video Formats
MP4, AVI, MOV, MKV, WebM, FLV

## Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd video-search-ai
```

### 2. Create Virtual Environment
```bash
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Install FFmpeg
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt-get install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

### 5. Start Qdrant Vector Database
```bash
cd docker
docker-compose up -d
```

## Usage

### Index a Video
```bash
python pipeline.py index /path/to/video.mp4
```

This will:
1. Extract audio and transcribe with Whisper
2. Extract keyframes every 5 seconds
3. Generate scene descriptions with BLIP
4. Detect objects with YOLO11
5. Create embeddings with BGE-M3
6. Store in Qdrant vector database

### Search Videos
```bash
python pipeline.py search "man talking about coffee"
```

Search supports:
- **Transcript search**: "what was said about coffee"
- **Scene search**: "red car in parking lot"
- **Object search**: "dog running"
- **Multi-modal**: Combines all sources

## Configuration

Edit `utils/config.py` to customize:

```python
# Model configurations
WHISPER_MODEL_SIZE = "large-v3"
VISION_MODEL_NAME = "Salesforce/blip-image-captioning-base"
YOLO_MODEL_NAME = "yolo11n.pt"
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# Processing configurations
KEYFRAME_INTERVAL = 5.0  # seconds between keyframes
CONFIDENCE_THRESHOLD = 0.5  # object detection threshold
BATCH_SIZE = 8  # embedding batch size
```

## Project Structure

```
video-search-ai/
├── core/                  # Core modules
├── models/                # Data models
├── api/                   # Search API
├── utils/                 # Utilities
├── docker/                # Docker configs
├── data/                  # Video storage
├── models_cache/          # Downloaded models
├── temp/                  # Temporary files
├── requirements.txt       # Python dependencies
├── pipeline.py           # Main entry point
└── README.md             # This file
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
