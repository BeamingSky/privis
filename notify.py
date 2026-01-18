# notify.py
import time
from plyer import notification

_last_notification_time = 0
COOLDOWN = 10  # seconds


def send_privacy_alert():
    global _last_notification_time

    now = time.time()
    if now - _last_notification_time < COOLDOWN:
        return  # prevent notification spam

    notification.notify(
        title="Privacy Alert",
        message="Someone seems to be staring at your screen.",
        app_name="Privacy Guard",
        timeout=5  # seconds notification stays
    )

    _last_notification_time = now
