import cvzone
from ultralytics import YOLO
import cv2


def lower_video_fps(input_path, output_path, target_fps):
    # Open the input video
    cap = cv2.VideoCapture(input_path)
    
    # Get original video properties
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Original FPS: {src_fps}")
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, target_fps, (width, height))
    
    # Calculate how many frames to skip (30 FPS to 10 FPS means keeping every 3rd frame)
    skip_interval = max(1, int(round(src_fps / target_fps)))
    
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Only write the frame if it matches our interval
        if frame_idx % skip_interval == 0:
            out.write(frame)
            
        frame_idx += 1

    # Release everything when job is finished
    cap.release()
    out.release()
    cv2.destroyAllWindows()



# Example usage: Lower a video to 10 FPS
video_path = r"C:\Users\lenovo\Downloads\slowVideo.mp4"

lower_video_fps(video_path, "output.mp4", 10)

video_path = "output.mp4"  # Path to the video file
    

cap = cv2.VideoCapture(video_path)

facemodel = YOLO('yolo11n.pt')
print(facemodel.names)



while cap.isOpened():
    rt, video = cap.read()
    if not rt:
        break
    video = cv2.resize(video, (700, 500))

    face_result = facemodel.predict(video,conf = 0.10, imgsz = 640, verbose=False)

    for info in face_result:
        parameters = info.boxes
        for box in parameters:
            # --- e-scooterist blackout (commented out) ---
            # Only black out e-scooterists; skip every other class
            if facemodel.names[int(box.cls)] != 'e-scooterist':
                continue
            
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            x1, y1 = max(x1, 0), max(y1, 0)
            
            h,w = y2-y1,x2-x1

            # --- original face blackout ---
            # x1, y1, x2, y2 = box.xyxy[0]
            # x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # padX = int((x2-x1)*.5)
            # padY = int((y2-y1)*.5)
            # x1 = max(x1-padX,0)
            # y1 = max(y1-padY,0)
            # x2 = x2+padX
            # y2 = y2+padY

            # h,w = y2-y1,x2-x1

            # cvzone.cornerRect(video,[x1,y1,w,h],l=9,rt=3)
            # cvzone.cornerRect(mainvideo, [x1, y1, w, h], l=9, rt=3)
            # cvzone.putTextRect(video,'Anonymized OUTPUT',[0,36])
            # cvzone.putTextRect(mainvideo, 'Input Video', [0, 36])
            face = video[y1:y1+h,x1:x1+w]
            # face = cv2.blur(face,(30,30))
            # video[y1:y1+h,x1:x1+w] = face
            face[:] = 0


    # allFeeds = cvzone.stackImages([mainvideo,video],2,0.80)
    cv2.imshow('frame', video)
    # cv2.imshow('face', face)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()