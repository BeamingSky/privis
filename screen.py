# screen.py
"""
Main runtime loop for Privacy Guard.

Responsibilities of this file:
1. Capture webcam frames
2. Detect faces (MediaPipe Face Detection)
3. Ensure temporal stability (avoid false positives)
4. Identify USER vs OTHER using face embeddings
5. Send ONLY OTHER faces to tracker.py
6. Draw UI (boxes + labels)

This file does NOT:
- store images
- learn faces
- trigger alerts directly
"""

import cv2
import time
import config
import pickle
import numpy as np
import mediapipe as mp
from tracker import update_faces


# -------------------------------------------------
# Load known face embeddings (created by encode_faces.py)
# -------------------------------------------------
with open("enrollment/encodings.pkl", "rb") as f:
    KNOWN_ENCODINGS = list(pickle.load(f).values())

# Distance threshold for identity matching
# Smaller value = stricter matching
DISTANCE_THRESHOLD = 0.6


# -------------------------------------------------
# Initialize MediaPipe models
# -------------------------------------------------

# Face Detection: finds WHERE a face is
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(
    model_selection=0,           # short-range (webcam)
    min_detection_confidence=0.6
)

# Face Mesh: used ONLY to generate embeddings (WHO the face is)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False)


# -------------------------------------------------
# Open webcam
# -------------------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not access webcam")


# -------------------------------------------------
# Temporal stability configuration
# -------------------------------------------------
# Number of consecutive frames a face must appear
# before we trust it as a real face
STABLE_FRAMES_REQUIRED = 8
face_stability_counter = 0


# -------------------------------------------------
# Helper function: check if embedding matches USER
# -------------------------------------------------
def is_user_embedding(embedding):
    """
    Compares a live face embedding with known embeddings.
    Returns True if match is found, else False.
    """
    distances = [
        np.linalg.norm(embedding - known)
        for known in KNOWN_ENCODINGS
    ]

    return distances and min(distances) < DISTANCE_THRESHOLD


# -------------------------------------------------
# Main camera loop
# -------------------------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror camera for natural view
    frame = cv2.flip(frame, 1)

    # Convert frame to RGB for MediaPipe
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run face detection
    detection_results = face_detection.process(rgb_frame)

    # Track whether any face appeared this frame
    face_detected_this_frame = False

    # Store centers of OTHER faces for tracker
    other_face_centers = []

    # Run face mesh once per frame (used for embeddings)
    mesh_results = face_mesh.process(rgb_frame)

    if detection_results.detections:
        for detection in detection_results.detections:

            # Detection confidence
            confidence = detection.score[0]
            if confidence < 0.7:
                continue

            face_detected_this_frame = True
            face_stability_counter += 1

            # Ignore unstable faces
            if face_stability_counter < STABLE_FRAMES_REQUIRED:
                continue

            # Bounding box (relative -> pixel)
            bbox = detection.location_data.relative_bounding_box
            h, w, _ = frame.shape
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # Default classification
            label = "OTHER"
            color = config.OTHER_COLOR

            # -------------------------------------------------
            # Identity check using embeddings
            # -------------------------------------------------
            if mesh_results.multi_face_landmarks:
                landmarks = mesh_results.multi_face_landmarks[0]

                embedding = np.array(
                    [[lm.x, lm.y, lm.z] for lm in landmarks.landmark],
                    dtype=np.float32
                ).flatten()

                if is_user_embedding(embedding):
                    label = "USER"
                    color = config.USER_COLOR
                else:
                    # Only OTHER faces are tracked
                    cx = x + bw // 2
                    cy = y + bh // 2
                    other_face_centers.append((cx, cy))

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + bw, y + bh),
                color,
                2
            )

            # Draw label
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
    # Update tracker with ONLY other faces
    # -------------------------------------------------
    if other_face_centers:
        update_faces(other_face_centers, is_other=True)

    # Reset stability counter if no face detected
    if not face_detected_this_frame:
        face_stability_counter = 0

    # Show output
    cv2.imshow("Privacy Guard", frame)

    # Exit key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -------------------------------------------------
# Cleanup
# -------------------------------------------------
cap.release()
cv2.destroyAllWindows()
