# Privacy Guard

A face recognition-based privacy protection system that monitors screen activity and alerts users when unauthorized faces are detected.

## Features

- Real-time face detection and recognition
- Screen monitoring
- Enrollment of authorized faces
- RAM monitoring
- System notifications

## Installation

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/privis.git
cd privis
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Enroll authorized faces:
```bash
cd enrollment
python capture_faces.py
python encode_faces.py
```

## Usage

Run the main application:
```bash
python main.py
```

Or use the screen monitoring interface:
```bash
python mScreen.py
```

## Project Structure

- `main.py` - Main application entry point
- `mScreen.py` - Screen monitoring interface
- `tracker.py` - Face tracking and recognition logic
- `facenet_embedder.py` - Face embedding generation
- `enrollment/` - Face enrollment utilities
- `models/` - Pre-trained models
- `utils/` - Utility functions

## Requirements

See `requirements.txt` for dependencies.
