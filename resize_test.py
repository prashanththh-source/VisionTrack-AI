
import cv2

camera = cv2.VideoCapture(0)

success, frame = camera.read()

if success:

    resized = cv2.resize(frame, (320, 240))

    print("Original:", frame.shape)
    print("Resized:", resized.shape)

    cv2.imshow("Original Image", frame)
    cv2.imshow("Resized Image", resized)

    cv2.waitKey(0)

camera.release()
cv2.destroyAllWindows()
