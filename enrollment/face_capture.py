# face_capture.py
def capture_faces(max_images=20):
    import cv2, os, mediapipe as mp, numpy as np

    SAVE_DIR = "known_faces"
    os.makedirs(SAVE_DIR, exist_ok=True)

    mp_face_detection = mp.solutions.face_detection
    detector = mp_face_detection.FaceDetection(
        model_selection=0,
        min_detection_confidence=0.7
    )

    cap = cv2.VideoCapture(0)
    prev_center = None
    stable_count = 0
    img_count = 0

    def is_blurry(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F).var() < 100

    while img_count < max_images:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        if results.detections:
            det = results.detections[0]
            bbox = det.location_data.relative_bounding_box

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            if bw > 140 and bh > 140:
                cx, cy = x + bw//2, y + bh//2
                if prev_center is None:
                    prev_center = (cx, cy)

                dist = np.linalg.norm(np.array(prev_center) - (cx, cy))
                stable_count = stable_count + 1 if dist < 15 else 0
                prev_center = (cx, cy)

                face = frame[y:y+bh, x:x+bw]

                if stable_count >= 5 and not is_blurry(face):
                    face = cv2.resize(face, (160, 160))
                    path = f"{SAVE_DIR}/user_{img_count}.jpg"
                    cv2.imwrite(path, face)
                    print(f"Saved {path}")
                    img_count += 1
                    stable_count = 0

                cv2.rectangle(frame, (x,y), (x+bw,y+bh), (0,255,0), 2)

        cv2.imshow("Enrollment Capture", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
