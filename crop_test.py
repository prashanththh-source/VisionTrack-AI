
import cv2

camera = cv2.VideoCapture(0)

success, frame = camera.read()

if success:

    # Crop a region of the image
    cropped = frame[100:300, 150:450]

    print("Original:", frame.shape)
    print("Cropped:", cropped.shape)

    cv2.imshow("Original", frame)
    cv2.imshow("Cropped", cropped)

    cv2.waitKey(0)

camera.release()
cv2.destroyAllWindows()
