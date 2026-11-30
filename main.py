import cv2
import mediapipe as mp
import time #worfk with time like how long eyes stay closed
import os #talks with os like module file already in the folder
import urllib.request #dowlaod things from internet

# 1. Download the model if it is missing
modelPath = "face_landmarker.task"

modelUrl = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
)

if not os.path.exists(modelPath):#check the model path exists in the folder
    print("Downloading face landmark model...")
    urllib.request.urlretrieve(modelUrl, modelPath)
    print("Model downloaded successfully!")


# 2. Set up MediaPipe Face Landmarker to detect facial land marks
baseOptions = mp.tasks.BaseOptions #provies basic settings
faceLandmarker = mp.tasks.vision.FaceLandmarker #assign the faca landmarker class to a shorter variable
faceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
runningMode = mp.tasks.vision.RunningMode #define how thetask process input


#create the configuration 
options = faceLandmarkerOptions(
    base_options=baseOptions(model_asset_path=modelPath), #tell to media pipe where to find the trained model
    running_mode=runningMode.VIDEO,  #tell media pipe that input is a vieo stream
    num_faces=1, #tell meida pipe to detect only one face
    output_face_blendshapes=True #return the blend shape along with the land marks
)

# 3. Open the phone camera
cap = cv2.VideoCapture("http://10.107.248.201:4747/video")

if not cap.isOpened():
    print("Cannot open phone camera")
    exit()

# Variables for monitoring
eyeClosedStart = None #when eyes first became closed
yawnStart = None #remember when the yawn started


#----------------------This scores comes from blendshape which is a way to represent or measure facial expression.
# For your project, you can use facial landmarks to calculate eye aspect ratio (EAR), 
# and blendshape scores to detect eye blinking and mouth opening. Both approaches can work together!

eyeClosedThreshold = 0.60  #if score is greater than 0.60 eye close detected
yawnThreshold = 0.60 #if score is greater than 0.60 yawn detected

eyeClosedSeconds = 1.5  #how long an event must continue to trigger an alert
yawnSeconds = 1.5

frameCount = 0 #this willbe increase every time code peocesses a new webcam frame
startTime = time.time()  #calculate how long the program has been running:


# 5. Start the face landmarker and main loop
with faceLandmarker.create_from_options(options) as landmarker:

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame")
            break

        # Mirror the image
        frame = cv2.flip(frame, 1)

        # Get frame size
        height, width, _ = frame.shape

        cv2.imshow("AI Driver Safety System", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print("Driver Safety System stopped.")