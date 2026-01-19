"""
User enrollment – FaceNet embedding generation with averaging
"""

import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
import onnxruntime as ort

# -------------------------------------------------
# Paths (ROOT-BASED)
# -------------------------------------------------

PROJECT_ROOT = os.getcwd()

KNOWN_FACES_DIR = os.path.join(PROJECT_ROOT, "known_faces")
OUTPUT_FILE = os.path.join(PROJECT_ROOT, "encodings.pkl")
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "facenet.onnx")

# -------------------------------------------------
# FaceNet ONNX setup
# -------------------------------------------------

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def get_embedding(face_img):
    """Generate FaceNet embedding"""

    face = cv2.resize(face_img, (160, 160))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32)

    face = face / 255.0
    face = (face - 0.5) / 0.5

    face = np.expand_dims(face, axis=0)

    embedding = session.run(
        [output_name],
        {input_name: face}
    )[0][0]

    embedding = embedding / np.linalg.norm(embedding)
    return embedding


# -------------------------------------------------
# MediaPipe Face Detection
# -------------------------------------------------

mp_face_detection = mp.solutions.face_detection

face_detector = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.7
)

# -------------------------------------------------
# Collect embeddings
# -------------------------------------------------

embeddings = []

print("Encoding enrolled faces...")

for file in os.listdir(KNOWN_FACES_DIR):

    if not file.lower().endswith((".png", ".jpg", ".jpeg")):
        continue

    img_path = os.path.join(KNOWN_FACES_DIR, file)
    image = cv2.imread(img_path)

    if image is None:
        continue

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = face_detector.process(rgb)

    if not results.detections:
        print(f"No face detected in {file}")
        continue

    h, w, _ = image.shape
    best_bbox = None
    best_area = 0

    for det in results.detections:
        bbox = det.location_data.relative_bounding_box
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        if bw * bh > best_area:
            best_area = bw * bh
            best_bbox = bbox

    if best_bbox is None:
        continue

    x = int(best_bbox.xmin * w)
    y = int(best_bbox.ymin * h)
    bw = int(best_bbox.width * w)
    bh = int(best_bbox.height * h)

    x = max(0, x)
    y = max(0, y)
    bw = min(bw, w - x)
    bh = min(bh, h - y)

    face_roi = image[y:y + bh, x:x + bw]

    if face_roi.size == 0:
        continue

    embeddings.append(get_embedding(face_roi))
    print(f"Encoded {file}")

# -------------------------------------------------
# Average & save
# -------------------------------------------------

if not embeddings:
    raise RuntimeError("No valid face embeddings generated")

mean_embedding = np.mean(embeddings, axis=0)
mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump({"user": mean_embedding}, f)

print("\nEnrollment complete.")
print(f"Images used: {len(embeddings)}")
print("You can now run screen.py")
