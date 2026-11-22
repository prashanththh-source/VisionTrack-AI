
import cv2
import time

from src.camera import Camera
from src.detector import ObjectDetector
from src.utils import draw_information, save_screenshot
from config import (
    MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    WINDOW_NAME
)


def main():

    print("Starting VisionTrack AI...")

    camera = Camera(
        CAMERA_INDEX,
        CAMERA_WIDTH,
        CAMERA_HEIGHT
    )

    detector = ObjectDetector(MODEL_PATH)

    previous_time = time.perf_counter()

    confidence = CONFIDENCE_THRESHOLD

    try:

        while True:

            frame = camera.read_frame()

            if frame is None:
                break

            result = detector.detect(
                frame,
                confidence
            )

            detections = detector.get_detections(result)

            output = result.plot()

            current_time = time.perf_counter()

            fps = 1 / max(
                current_time - previous_time,
                1e-6
            )

            previous_time = current_time

            output = draw_information(
                output,
                detections,
                fps
            )

            cv2.imshow(WINDOW_NAME, output)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            elif key == ord("s"):
                save_screenshot(output)

            elif key == ord("1"):
                confidence = 0.25
                print("Confidence: 25%")

            elif key == ord("2"):
                confidence = 0.50
                print("Confidence: 50%")

            elif key == ord("3"):
                confidence = 0.75
                print("Confidence: 75%")

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("VisionTrack AI stopped!")


if __name__ == "__main__":
    main()
