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
cap = cv2.VideoCapture("http://172.17.67.49:4747/video")

if not cap.isOpened():
    print("Cannot open phone camera")
    exit()

print("Setup OK")
cap.release()