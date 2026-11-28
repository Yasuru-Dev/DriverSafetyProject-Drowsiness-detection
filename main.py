import cv2
import mediapipe as mp
import time
import os
import urllib.request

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
