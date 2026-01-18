# facenet_embedder.py
import cv2
import numpy as np
import os
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "facenet.onnx")

session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name


def get_embedding(face_img):
    """
    FaceNet embedding generator (NHWC model)
    """

    # Resize to FaceNet input
    face = cv2.resize(face_img, (160, 160))

    # BGR -> RGB
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

    # Convert to float32
    face = face.astype(np.float32)

    # FaceNet normalization [-1, 1]
    face = face / 255.0
    face = (face - 0.5) / 0.5

    # NHWC + batch
    face = np.expand_dims(face, axis=0)  # (1, 160, 160, 3)

    # Inference
    embedding = session.run(
        [output_name],
        {input_name: face}
    )[0][0]

    # L2 normalize
    embedding = embedding / np.linalg.norm(embedding)

    return embedding
