import cv2

cap = cv2.VideoCapture("http://172.17.81.216:4747/video")

if not cap.isOpened():
    print("Cannot open phone camera")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Cannot read camera frame")
        break

    frame = cv2.flip(frame, 1)
    cv2.imshow("Driver Safety System", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()