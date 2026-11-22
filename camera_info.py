import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera unavailable")
    exit()

success, frame = camera.read()

if success:
    height, width, channels = frame.shape

    print("Frame captured successfully!")
    print("Width:", width)
    print("Height:", height)
    print("Channels:", channels)
    print("Total pixels:", width * height)

camera.release()