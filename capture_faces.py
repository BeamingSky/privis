# capture_faces.py
"""
Guided face enrollment for Privacy Guard.

Goal of this script:
- Open the webcam
- Guide the user through head poses (CENTER, LEFT, RIGHT, UP, DOWN)
- Capture clean face images for each pose
- Save them for later face recognition / embedding

This is similar to how phone face-unlock enrollment works.
"""

import cv2
import os
import time
import mediapipe as mp


# -------------------------------------------------
# CONFIGURATION SECTION
# -------------------------------------------------

# Folder where captured face images will be stored
SAVE_DIR = "known_faces"

# How many images to save for EACH pose
IMAGES_PER_POSE = 4

# Minimum delay between captures (prevents motion blur & duplicates)
CAPTURE_DELAY = 0.6  # seconds

# Create save directory if it doesn't exist
os.makedirs(SAVE_DIR, exist_ok=True)

# Ordered list of poses to capture
POSES = ["CENTER", "LEFT", "RIGHT", "UP", "DOWN"]

# Tracks which pose we are currently collecting
current_pose_index = 0

# Tracks how many images we have saved for each pose
pose_counts = {pose: 0 for pose in POSES}


# -------------------------------------------------
# MEDIAPIPE FACE DETECTION SETUP
# -------------------------------------------------

# Load MediaPipe's face detection module
mp_face_detection = mp.solutions.face_detection

# Create a face detector instance
face_detector = mp_face_detection.FaceDetection(
    model_selection=0,          # Short-range model (best for webcam distance)
    min_detection_confidence=0.6  # Detection must be >= 60% confident
)


# -------------------------------------------------
# WEBCAM INITIALIZATION
# -------------------------------------------------

# Open default webcam (0 = built-in camera)
cap = cv2.VideoCapture(0)

# If webcam cannot be accessed, stop the program immediately
if not cap.isOpened():
    raise RuntimeError("Could not access webcam")

print("Guided face enrollment started.")
print("Follow on-screen instructions.")


# -------------------------------------------------
# CAPTURE STATE VARIABLES
# -------------------------------------------------

# Stores the time when the last image was captured
# Used to enforce CAPTURE_DELAY
last_capture_time = 0

# Sequential counter for filenames: user_1.png, user_2.png, etc.
image_counter = 1


# -------------------------------------------------
# HELPER FUNCTION: ESTIMATE POSE FROM FACE POSITION
# -------------------------------------------------
def detect_pose(cx, cy, frame_w, frame_h):
    """
    Determines head pose based on where the face center is on screen.

    This is NOT true head rotation.
    It is a position-based approximation.

    cx, cy     -> center of detected face
    frame_w/h -> frame dimensions
    """

    if cx < frame_w * 0.4:
        return "LEFT"

    elif cx > frame_w * 0.6:
        return "RIGHT"

    elif cy < frame_h * 0.4:
        return "UP"

    elif cy > frame_h * 0.6:
        return "DOWN"

    else:
        return "CENTER"


# -------------------------------------------------
# MAIN CAPTURE LOOP
# -------------------------------------------------

# Loop until all poses are fully captured
while current_pose_index < len(POSES):

    # Read a frame from the webcam
    ret, frame = cap.read()

    # If frame read fails, exit loop safely
    if not ret:
        break

    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)

    # Extract frame height and width
    frame_h, frame_w, _ = frame.shape


    # -------------------------------------------------
    # PREPARE FRAME FOR MEDIAPIPE
    # -------------------------------------------------

    # OpenCV uses BGR color format
    # MediaPipe requires RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run face detection model on the frame
    # This performs ML inference internally
    results = face_detector.process(rgb)


    # Determine which pose we currently want
    target_pose = POSES[current_pose_index]


    # -------------------------------------------------
    # IF A FACE IS DETECTED
    # -------------------------------------------------
    if results.detections:

        # Select the most confident detected face
        detection = results.detections[0]

        # Bounding box values are RELATIVE (0.0 to 1.0)
        bbox = detection.location_data.relative_bounding_box


        # Convert relative bounding box to pixel values
        x = int(bbox.xmin * frame_w) # left edge of face in pixels
        y = int(bbox.ymin * frame_h) # top edge of face in pixels
        w = int(bbox.width * frame_w) # width of face in pixels
        h = int(bbox.height * frame_h) # height of face in pixels


        # Safety guard values so box never goes outside the frame
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame_w - x)
        h = min(h, frame_h - y)


        # Compute face center point
        cx = x + w // 2
        cy = y + h // 2


        # Determine current head pose
        detected_pose = detect_pose(cx, cy, frame_w, frame_h)


        # Draw face bounding box for visual feedback
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )


        # -------------------------------------------------
        # CONTROLLED IMAGE CAPTURE
        # -------------------------------------------------

        now = time.time()

        # Only capture if detected pose matches target pose
        if detected_pose == target_pose:

            # Ensure enough time passed since last capture
            if now - last_capture_time >= CAPTURE_DELAY:

                # Crop the face region (Cropping)
                face_roi = frame[y:y+h, x:x+w]

                # Ensure the cropped image is valid
                if face_roi.size > 0:

                    # Generate filename
                    filename = f"user_{image_counter}.png"

                    # Save face image
                    cv2.imwrite(os.path.join(SAVE_DIR, filename), face_roi)

                    # Update counters
                    pose_counts[target_pose] += 1
                    image_counter += 1
                    last_capture_time = now

                    # Show progress in terminal
                    print(f"{target_pose}: {pose_counts[target_pose]}/{IMAGES_PER_POSE}")

                    # If enough images for this pose, move to next pose
                    if pose_counts[target_pose] >= IMAGES_PER_POSE:
                        current_pose_index += 1


    # -------------------------------------------------
    # UI OVERLAY
    # -------------------------------------------------

    # Show required pose
    cv2.putText(
        frame,
        f"POSE: {target_pose}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Instruction text
    cv2.putText(
        frame,
        "Move your head to match the pose",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # Display the frame
    cv2.imshow("Guided Face Enrollment", frame)

    # Exit if user presses 'q'
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -------------------------------------------------
# CLEANUP
# -------------------------------------------------

# Release webcam
cap.release()

# Close OpenCV windows
cv2.destroyAllWindows()

print("Enrollment complete.")
print("Now run encode_faces.py")
