# encode_faces.py
"""
User enrollment – FaceNet embedding generation with averaging

What this script does:
1. Loads face images from known_faces/
2. Detects faces using MediaPipe
3. Generates FaceNet embeddings for each image
4. Averages embeddings into ONE stable identity vector
5. Saves encodings.pkl in TWO places:
   - local folder (backup)
   - project root (used by screen.py)

Why averaging?
- Reduces noise from lighting, pose, and expression
- Prevents flickering identity matches at runtime
"""

import sys
import os
import cv2
import pickle
import numpy as np
import mediapipe as mp

# -------------------------------------------------
# Project path setup
# -------------------------------------------------

# Absolute path to this file
CURRENT_FILE = os.path.abspath(__file__)

# enrollment/ directory
CURRENT_DIR = os.path.dirname(CURRENT_FILE)

# Project root directory (privacy-guard/)
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

# Allow imports from project root
sys.path.append(PROJECT_ROOT)

# -------------------------------------------------
# Imports from project
# -------------------------------------------------

from facenet_embedder import get_embedding


# -------------------------------------------------
# Paths
# -------------------------------------------------

# Folder containing enrolled face images
KNOWN_FACES_DIR = os.path.join(PROJECT_ROOT, "known_faces")

# Output paths
LOCAL_OUTPUT_FILE = os.path.join(CURRENT_DIR, "encodings.pkl")
ROOT_OUTPUT_FILE = os.path.join(PROJECT_ROOT, "encodings.pkl")


# -------------------------------------------------
# MediaPipe Face Detection Setup
# -------------------------------------------------

mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,           # Short-range model (webcam optimized)
    min_detection_confidence=0.7 # Stricter for clean enrollment
)


# -------------------------------------------------
# Collect Face Embeddings
# -------------------------------------------------

embeddings = []

print("Encoding enrolled faces...")

for file in os.listdir(KNOWN_FACES_DIR):

    # Skip non-image files
    if not file.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(KNOWN_FACES_DIR, file)
    image = cv2.imread(img_path)

    if image is None:
        continue

    # Convert BGR → RGB for MediaPipe
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)

    if not results.detections:
        print(f"No face detected in {file}")
        continue

    # -------------------------------------------------
    # Select the largest detected face (safety)
    # -------------------------------------------------

    h, w, _ = image.shape
    best_bbox = None
    best_area = 0

    for det in results.detections:
        bbox = det.location_data.relative_bounding_box
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)
        area = bw * bh

        if area > best_area:
            best_area = area
            best_bbox = bbox

    if best_bbox is None:
        continue

    # -------------------------------------------------
    # Convert bounding box to pixel coordinates
    # -------------------------------------------------

    x = int(best_bbox.xmin * w)
    y = int(best_bbox.ymin * h)
    bw = int(best_bbox.width * w)
    bh = int(best_bbox.height * h)

    # Clamp box inside image
    x = max(0, x)
    y = max(0, y)
    bw = min(bw, w - x)
    bh = min(bh, h - y)

    face_roi = image[y:y+bh, x:x+bw]

    if face_roi.size == 0:
        continue

    # -------------------------------------------------
    # Generate FaceNet embedding
    # -------------------------------------------------

    embedding = get_embedding(face_roi)
    embeddings.append(embedding)

    print(f"Encoded {file}")


# -------------------------------------------------
# Average & normalize embeddings
# -------------------------------------------------

if not embeddings:
    raise RuntimeError("No valid face embeddings generated")

# Average embeddings (noise reduction)
mean_embedding = np.mean(embeddings, axis=0)

# Normalize for cosine similarity
mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)


# -------------------------------------------------
# Save embeddings (TWO COPIES)
# -------------------------------------------------

data = {
    "user": mean_embedding
}

# Save local backup
with open(LOCAL_OUTPUT_FILE, "wb") as f:
    pickle.dump(data, f)

# Save root copy for screen.py
with open(ROOT_OUTPUT_FILE, "wb") as f:
    pickle.dump(data, f)

print("\nEnrollment complete.")
print(f"Images used: {len(embeddings)}")
print("Saved encodings.pkl to:")
print(f"- {LOCAL_OUTPUT_FILE}")
print(f"- {ROOT_OUTPUT_FILE}")
print("You can now run screen.py")
