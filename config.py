# config.py

# Face area ratio thresholds (face_area / frame_area)

# If face covers MORE than this ratio -> close to screen -> USER
FACE_CLOSE_RATIO = 0.04   # 7% of screen

# If face covers LESS than this ratio -> far from screen -> OTHER
FACE_FAR_RATIO = 0.02     # 2% of screen

# Colors
USER_COLOR = (0, 255, 0)      # Green
OTHER_COLOR = (0, 0, 255)     # Red

# Font settings
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2