
import cv2
import time

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera unavailable")
    exit()

previous_time = time.perf_counter()

while True:

    success, frame = camera.read()

    if not success:
        break

    height, width, channels = frame.shape

    current_time = time.perf_counter()
    fps = 1 / max(current_time - previous_time, 1e-6)
    previous_time = current_time

    # Display camera information
    cv2.putText(
        frame,
        f"Resolution: {width}x{height}",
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

    cv2.imshow("VisionTrack AI - Camera Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
