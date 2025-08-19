import cv2
from sort import *
import math
import numpy as np
from ultralytics import YOLO
import cvzone
import csv
from datetime import datetime 

cap = cv2.VideoCapture('cars2.mp4')
model = YOLO('yolov8n.pt')

classnames = []
with open('classes.txt', 'r') as f:
    classnames = f.read().splitlines()

tracker = Sort(max_age=20)
line = [300, 450, 600, 450]
counter = []  # Stores actual SORT ids that have crossed
id_map = {}   # Maps SORT id -> our ordered id (vehicle 0, 1, ...), e.g., {23:0, 76:1, ...}
next_vehicle_id = 1

# Write CSV header if file doesn't exist/new
import os
if not os.path.exists('vehiclelog.csv'):
    with open('vehiclelog.csv', mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['vehicle_id', 'date', 'time', 'x1', 'y1', 'x2', 'y2'])

while True:
    ret, frame = cap.read()
    if not ret:
        cap = cv2.VideoCapture('cars2.mp4')
        continue

    detections = np.empty((0, 5))
    result = model(frame, stream=1)
    for info in result:
        boxes = info.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = box.conf[0]
            classindex = int(box.cls[0])
            objectdetect = classnames[classindex]
            conf = math.ceil(float(conf) * 100)
            if (objectdetect in ["car", "bus", "truck"]) and conf > 60:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                new_detection = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, new_detection))

    track_result = tracker.update(detections)
    cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (0,255,255), 7)

    for results in track_result:
        x1, y1, x2, y2, sort_id = [int(i) for i in results]
        w, h = x2 - x1, y2 - y1
        cx, cy = x1 + w // 2, y1 + h // 2

        # Map SORT id to our order, if not already mapped
        if sort_id not in id_map:
            id_map[sort_id] = next_vehicle_id
            next_vehicle_id += 1

        our_id = id_map[sort_id]  # This is the vehicle id we use

        cv2.circle(frame, (cx, cy), 6, (0, 0, 255), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cvzone.putTextRect(frame, f'Vehicle {our_id}',
                           [x1 + 8, y1 - 12], thickness=2, scale=1.5)

        # Check crossing
        if line[0] < cx < line[2] and line[1] - 20 < cy < line[1] + 20:
            cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (0, 0, 255), 15)
            if sort_id not in counter:
                counter.append(sort_id)

                # Log to CSV only ONCE PER VEHICLE
                dt = datetime.now()
                date_str = dt.strftime('%Y-%m-%d')
                time_str = dt.strftime('%H:%M:%S')
                with open('vehiclelog.csv', mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([our_id, date_str, time_str, x1, y1, x2, y2])
    
    cvzone.putTextRect(frame, f'Total Vehicles = {len(counter)}', [290, 34], thickness=2, scale=1.3, border=2)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cvzone.putTextRect(frame, f'Time: {timestamp}', [frame.shape[1] - 400, 40], thickness=2, scale=1.5, border=2)

    cv2.imshow('frame', frame)
    if cv2.waitKey(1) == 27:  # Escape key
        break

cap.release()
cv2.destroyAllWindows()
