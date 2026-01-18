# screen.py
"""
Privacy Guard – Runtime Face Identity & Tracking

This script runs AFTER enrollment is complete.

High-level pipeline:
1. Capture frames from webcam
2. Detect all faces in the frame
3. Crop each face
4. Convert face → embedding (FaceNet)
5. Smooth identity decision over time
6. USER faces → green box
7. OTHER faces → red box + tracking alert

Design priorities:
- Fast (CPU-friendly)
- Stable identity (no flickering labels)
- Simple MediaPipe Face Detection (no Tasks API)
"""

import cv2
import pickle
import numpy as np
import mediapipe as mp
from collections import deque

import config                      # UI colors, fonts, styles
from tracker import update_faces   # Handles tracking of OTHER faces
from facenet_embedder import get_embedding  # Face → numerical identity


# -------------------------------------------------
# Load enrolled user embedding
# -------------------------------------------------

# Load encodings.pkl generated during enrollment
with open("encodings.pkl", "rb") as f:
    data = pickle.load(f)

# This is the ONE stable identity vector for the user
USER_EMBEDDING = data["user"]

# Cosine similarity threshold
# Higher = stricter matching
# Lowering: fewer false intruders but more false accepts. Raising: better security, but more false rejections—flicker
SIM_THRESHOLD = 0.65


# -------------------------------------------------
# Temporal smoothing setup
# -------------------------------------------------

# Number of recent embeddings to remember
# At ~30 FPS, 9 frames is about 300 milliseconds. Smaller values (like 3–5) react faster but flicker more. Larger values (15–20) are very stable but feel sluggish when someone new enters the frame.
EMBED_BUFFER_SIZE = 9

# Stores embeddings from the last N frames
embedding_buffer = deque(maxlen=EMBED_BUFFER_SIZE)


def is_user_smoothed(new_embedding):
    """
    Decides whether a face belongs to the USER or OTHER.

    This function:
    - Stores recent embeddings
    - Averages them
    - Compares the average with USER_EMBEDDING

    This prevents flickering identity decisions.
    """

    # Add current frame embedding to buffer
    embedding_buffer.append(new_embedding)

    # During first few frames, assume USER
    # (prevents instant false negatives)
    if len(embedding_buffer) < EMBED_BUFFER_SIZE:
        return True, 1.0

    # Average embeddings across recent frames
    avg_embedding = np.mean(embedding_buffer, axis=0)

    # Normalize for cosine similarity
    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

    # Cosine similarity with enrolled user
    similarity = np.dot(avg_embedding, USER_EMBEDDING)

    # Decide identity
    return similarity >= SIM_THRESHOLD, similarity


# -------------------------------------------------
# MediaPipe Face Detection Setup
# -------------------------------------------------

# Load classic MediaPipe face detection
mp_face_detection = mp.solutions.face_detection

# Create face detector instance
face_detector = mp_face_detection.FaceDetection(
    model_selection=0,      # Short-range model (best for webcam)
    min_detection_confidence=0.6
)


# -------------------------------------------------
# Open webcam
# -------------------------------------------------

cap = cv2.VideoCapture(0)

# Fail fast if webcam not accessible
if not cap.isOpened():
    raise RuntimeError("Could not access webcam")


# -------------------------------------------------
# Main runtime loop
# -------------------------------------------------

while True:

    # Read frame from webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror frame for natural user movement
    frame = cv2.flip(frame, 1)

    # Extract frame dimensions
    frame_h, frame_w, _ = frame.shape

    # Convert BGR → RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run face detection
    results = face_detector.process(rgb_frame)

    # Store centers of OTHER faces only
    other_face_centers = []


    # -------------------------------------------------
    # Process detected faces
    # -------------------------------------------------
    if results.detections:

        # Loop through ALL detected faces
        for detection in results.detections:

            # Get relative bounding box (0–1 range)
            bbox = detection.location_data.relative_bounding_box

            # Convert relative values to pixel coordinates
            x = int(bbox.xmin * frame_w)
            y = int(bbox.ymin * frame_h)
            w = int(bbox.width * frame_w)
            h = int(bbox.height * frame_h)

            # Clamp bounding box safely inside frame
            x = max(0, x)
            y = max(0, y)
            w = min(w, frame_w - x)
            h = min(h, frame_h - y)

            # Crop face region
            face_roi = frame[y:y + h, x:x + w]
            if face_roi.size == 0:
                continue


            # -------------------------------------------------
            # Identity recognition
            # -------------------------------------------------

            # Convert face image to FaceNet embedding
            embedding = get_embedding(face_roi)

            is_user, similarity = is_user_smoothed(embedding)

            if is_user:
                label = f"USER {similarity:.2f}"
                color = config.USER_COLOR
            else:
                label = f"OTHER {similarity:.2f}"
                color = config.OTHER_COLOR


                # Compute center for tracking
                cx = x + w // 2
                cy = y + h // 2
                other_face_centers.append((cx, cy))


            # -------------------------------------------------
            # Draw UI elements
            # -------------------------------------------------

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Draw label above box
            cv2.putText(
                frame,
                label,
                (x, y - 10),
                config.FONT,
                config.FONT_SCALE,
                color,
                config.FONT_THICKNESS
            )


    # -------------------------------------------------
    # Update tracker ONLY for OTHER faces
    # -------------------------------------------------
    if other_face_centers:
        update_faces(other_face_centers, is_other=True)


    # -------------------------------------------------
    # Display output
    # -------------------------------------------------
    cv2.imshow("Privacy Guard", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -------------------------------------------------
# Cleanup
# -------------------------------------------------

cap.release()
cv2.destroyAllWindows()
