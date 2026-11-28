import cv2

for backendName, backend in [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF)]:
    for cameraIndex in range(5):
        cap = cv2.VideoCapture(cameraIndex, backend)
        opened = cap.isOpened()
        gotFrame = cap.read()[0] if opened else False
        print(backendName, cameraIndex, "opened:", opened, "frame:", gotFrame)
        cap.release()