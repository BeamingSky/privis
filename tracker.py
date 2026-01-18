"""
Tracks NON-USER faces over time.
If a face stays visible (staring) for too long → trigger privacy alert.

Important:
- This file does NOT detect faces
- It receives face positions from screen.py
- It only remembers faces, matches them across frames,
  measures time, and decides when to alert
"""

import time
import math
import notify          # Handles sending privacy alerts
import itertools       # Used to generate unique face IDs


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

MAX_TRACKED = 10
# Maximum number of faces that can be tracked at once
# Prevents memory growth if many people pass by

STARE_THRESHOLD = 3.0
# Number of seconds a face must stay visible
# before being considered a privacy threat

POSITION_TOLERANCE = 60
# Pixel distance threshold to decide whether
# two detections belong to the same face

FACE_TIMEOUT = 1.5
# If a face is not seen for this many seconds,
# it is forgotten completely


# -------------------------------------------------
# FACE ID GENERATOR
# -------------------------------------------------

# Generates unique face IDs: 0, 1, 2, 3, ...
_face_id_gen = itertools.count()


# -------------------------------------------------
# TRACKED FACE STORAGE
# -------------------------------------------------

# tracked_faces is a dictionary that stores all active faces
#
# Structure:
# {
#   face_id: {
#       "center": (cx, cy),        # current face position
#       "start_time": float,       # when tracking started
#       "last_seen": float,        # last frame time seen
#       "seek_time": float,        # accumulated visible time
#       "alert_sent": bool,        # alert already triggered?
#       "last_alert_time": float   # when alert was sent
#   }
# }

tracked_faces = {}


# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def _distance(p1, p2):
    """
    Computes Euclidean distance between two points.
    Used to decide if two face centers are the same face.
    """
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _match_existing(center):
    """
    Tries to match a detected face with an existing tracked face.

    If the distance between centers is small enough,
    they are treated as the same person.

    Returns:
    - face_id if match found
    - None if this is a new face
    """
    for face_id, data in tracked_faces.items():
        if _distance(center, data["center"]) < POSITION_TOLERANCE:
            return face_id
    return None


# -------------------------------------------------
# MAIN TRACKER FUNCTION
# -------------------------------------------------

def update_faces(face_centers, is_other=True):
    """
    Updates tracker state for the current frame.

    Parameters:
    - face_centers : list of (cx, cy) positions
                     ONLY for NON-USER faces
    - is_other     : safety flag, tracker runs only for intruders
    """

    # If this frame contains no intruders, do nothing
    if not is_other:
        return

    now = time.time()     # current timestamp
    seen_ids = set()      # face IDs seen in this frame


    # -------------------------------------------------
    # MATCH EXISTING FACES OR CREATE NEW ONES
    # -------------------------------------------------

    for center in face_centers:

        # Try to match this face with an existing one
        matched_id = _match_existing(center)

        if matched_id is not None:
            # Existing face found
            data = tracked_faces[matched_id]

            # Time passed since last frame
            delta = now - data["last_seen"]

            # Accumulate visible (staring) time
            data["seek_time"] += delta

            # Update timestamps and position
            data["last_seen"] = now
            data["center"] = center

            seen_ids.add(matched_id)


            # -------------------------------------------------
            # ALERT LOGIC
            # -------------------------------------------------

            # If face has stared long enough
            # and alert was not already sent
            if (
                data["seek_time"] >= STARE_THRESHOLD
                and not data["alert_sent"]
            ):
                notify.send_privacy_alert()   # trigger alert
                data["alert_sent"] = True     # prevent repeat alerts
                data["last_alert_time"] = now

        else:
            # -------------------------------------------------
            # NEW FACE DETECTED
            # -------------------------------------------------

            face_id = next(_face_id_gen)

            tracked_faces[face_id] = {
                "center": center,
                "start_time": now,
                "last_seen": now,
                "seek_time": 0.0,
                "alert_sent": False,
                "last_alert_time": 0.0
            }

            seen_ids.add(face_id)


    # -------------------------------------------------
    # REMOVE STALE (DISAPPEARED) FACES
    # -------------------------------------------------

    # Any face not seen recently is removed completely
    to_delete = [
        face_id
        for face_id, data in tracked_faces.items()
        if now - data["last_seen"] > FACE_TIMEOUT
    ]

    for face_id in to_delete:
        del tracked_faces[face_id]


    # -------------------------------------------------
    # LIMIT MAX TRACKED FACES
    # -------------------------------------------------

    # If too many faces are tracked,
    # remove the least threatening one
    if len(tracked_faces) > MAX_TRACKED:
        weakest = min(
            tracked_faces.items(),
            key=lambda item: item[1]["seek_time"]
        )[0]

        del tracked_faces[weakest]
