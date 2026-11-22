import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not access webcam.")
    exit()

print("Webcam started successfully!")

while True:
    success, frame = camera.read()

    if not success:
        print("Unable to capture frame.")
        break

    cv2.imshow("VisionTrack AI - Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()

print("Webcam closed successfully!")