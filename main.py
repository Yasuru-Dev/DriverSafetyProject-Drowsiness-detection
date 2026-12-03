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

lastTimestampMs = 0
lastStatus = ""  # NEW: remembers the previous status so we print only on change


# 5. Start the face landmarker and main loop
with faceLandmarker.create_from_options(options) as landmarker: #build the face ai using  the options settings

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame")
            break

        # Mirror the image
        frame = cv2.flip(frame, 1)

        # Get frame size
        height, width, _ = frame.shape

        # Convert BGR to RGB (MediaPipe expects RGB)
        rgbFrame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # convert the frame in a MediaPipe image
        mpImage = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgbFrame
        )

        # media pipe needs to know the time associated with each video frame.
        # Timestamp must strictly increase in video mode
        timestampMs = int(time.monotonic() * 1000)

        if timestampMs <= lastTimestampMs:
         timestampMs = lastTimestampMs + 1

        lastTimestampMs = timestampMs

        # Detect face landmarks
        results = landmarker.detect_for_video(mpImage, timestampMs)

        # Default status when no face is found
        status = "No face detected"
        color = (0, 0, 255)


        #this part basically do 478 points (0.0 to 1.0)  →  convert to pixels  →  draw on the frame using cv2

        #process the detected face 
        if results.face_landmarks:#if face found

            landmarks = results.face_landmarks[0] #code can access point one by one

            status = "Driver Alert"  # NEW: face found, eyes open
            color = (0, 255, 0)      # NEW: green

            # convert mediapipes normalized coordinates in to actual pixel coordinates
            xValues = [int(point.x * width) for point in landmarks]
            yValues = [int(point.y * height) for point in landmarks]

            xMin = min(xValues) #find the boarders of the face for drawing a rectangle
            xMax = max(xValues)
            yMin = min(yValues)
            yMax = max(yValues)

            # Draw the face rectangle (green)
            cv2.rectangle(frame, (xMin, yMin), (xMax, yMax), (0, 255, 0), 2)
            #(xMin, yMin)-Top-left corner, (xMax, yMax)-Bottom-right corner 2 measn line thickness

        

            # Draw selected eye and mouth points (blue) ot of 478
            selectedPoints = [
                33, 133, 159, 145,      # right eye ----- 33,133 means two corners nd 159,145 means upper and lower eyelid
                362, 263, 386, 374,     # left eye ----same
                13, 14, 61, 291         # mouth corners and upper and lower lip
            ]

            for index in selectedPoints:
                point = landmarks[index]
                x = int(point.x * width)
                y = int(point.y * height)
                cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)


            #read the blendshape Scores
            # Default scores (used if blendshapes are missing)
            eyeLeft = 0.0
            eyeRight = 0.0
            jawOpen = 0.0

            if results.face_blendshapes:

                blendshapes = results.face_blendshapes[0] #only track one face

                for category in blendshapes: #The loop runs 52 times. Each round, category is one expression:

                    name = category.category_name
                    score = category.score

                    if name == "eyeBlinkLeft":
                        eyeLeft = score

                    elif name == "eyeBlinkRight":
                        eyeRight = score

                    elif name == "jawOpen":
                        jawOpen = score

            # Temporary test: remove later
            #print(f"L: {eyeLeft:.2f}  R: {eyeRight:.2f}  Jaw: {jawOpen:.2f}")
            
            
            #Detect Prolonged Eye Closure
            # Eyes count as closed when BOTH scores are high
            eyesClosed = (
                eyeLeft > eyeClosedThreshold
                and eyeRight > eyeClosedThreshold
            )

            currentTime = time.time() # measure how long the eyes stay closed.

            if eyesClosed: #if previpous eye closed is true

                if eyeClosedStart is None: #next time it willl be current time, but first time it will be none
                    eyeClosedStart = currentTime

                closedDuration = currentTime - eyeClosedStart

                if closedDuration >= eyeClosedSeconds:
                    status = "DROWSINESS WARNING!"
                    color = (0, 0, 255)
                else:
                    status = "Eyes closed"
                    color = (0, 165, 255)
                #print(status)
                #2 seconds of eyes closed is a warning

            else:
                eyeClosedStart = None
                closedDuration = 0

            
            # Detect Yawning
            # Mouth counts as wide open when jaw score is high
            if jawOpen > yawnThreshold:

                if yawnStart is None:
                    yawnStart = currentTime

                yawnDuration = currentTime - yawnStart

                if yawnDuration >= yawnSeconds:
                    status = "Possible Yawning"
                    color = (0, 165, 255)

            else:
                yawnStart = None
                yawnDuration = 0
#yawnThreshold is 0.60 from Part 2. The jaw must be opened wide, which separates a yawn from normal talking or a small mouth opening.

                        # Show scores on the video
            cv2.putText(frame, f"Eye L: {eyeLeft:.2f}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Eye R: {eyeRight:.2f}", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Jaw: {jawOpen:.2f}", (20, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

         #print the status in the terminal only when it changes
        if status != lastStatus:
            print(status)
            lastStatus = status


        cv2.imshow("AI Driver Safety System", frame)

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
print("Driver Safety System stopped.")