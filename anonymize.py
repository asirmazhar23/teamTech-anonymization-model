from ultralytics import YOLO
import cv2
#copy the video you want to anonymize as a path
VIDEO_PATH = r"yourVideoPath.mp4"
TARGET_FPS = 8

cap = cv2.VideoCapture(VIDEO_PATH)

facemodel = YOLO('yolo11n.pt')
#print(facemodel.names) (for class names)

# Work out how many frames to skip to get down to TARGET_FPS.
# 30 FPS video at TARGET_FPS 10 -> keep 1 frame out of every 3
original_fps = cap.get(cv2.CAP_PROP_FPS)
skip = round(original_fps / TARGET_FPS)
if skip < 1:
    skip = 1  # video is already slower than target fps

frame_idx = 0

# Read the video frame by frame
while cap.isOpened():
    rt, video = cap.read()
    if not rt:
        break  # no more frames, video has ended

    # Skip frames to lower the FPS
    frame_idx = frame_idx + 1
    if (frame_idx - 1) % skip != 0:
        continue  # not one of the frames we keep, go to the next frame

    video = cv2.resize(video, (700, 500))

    # Detect people. classes=[0] means only look for class 0, which is 'person'
    face_result = facemodel.predict(video, conf=0.10, imgsz=640, classes=[0], verbose=False)

    for info in face_result:
        # Black out each person box
        for box in info.boxes:
            # Corners of the box: (x1, y1) = top-left, (x2, y2) = bottom-right
            x1, y1, x2, y2 = box.xyxy[0]
            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)

            # Boxes can go slightly off the edge of the image, so clamp to 0
            if x1 < 0:
                x1 = 0
            if y1 < 0:
                y1 = 0

            # Set every pixel inside the box to black (0)
            video[y1:y2, x1:x2] = 0

    cv2.imshow('frame', video)

    # Wait 1 ms for a key press; quit if it was 'q'
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
