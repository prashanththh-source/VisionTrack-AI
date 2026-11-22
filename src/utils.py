
import cv2
from collections import Counter


def count_objects(detections):

    object_counts = Counter(
        item["name"] for item in detections
    )

    return object_counts


def draw_information(frame, detections, fps):

    object_counts = count_objects(detections)

    cv2.putText(
        frame,
        f"Total Objects: {len(detections)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    y_position = 110

    for name, count in object_counts.items():

        text = f"{name}: {count}"

        cv2.putText(
            frame,
            text,
            (20, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        y_position += 30

    return frame
import os
from datetime import datetime


def save_screenshot(frame):

    folder = "outputs/screenshots"

    os.makedirs(folder, exist_ok=True)

    filename = datetime.now().strftime(
        "detection_%Y%m%d_%H%M%S.png"
    )

    path = os.path.join(folder, filename)

    cv2.imwrite(path, frame)

    print("Screenshot saved:", path)
