import streamlit as st
import cv2
import numpy as np
import math
import pandas as pd
import csv
import os
from datetime import datetime
from ultralytics import YOLO
import tempfile
from PIL import Image
import cvzone
from sort import Sort  # You need to have sort.py or the sort module installed

# --- Streamlit Setup ---
st.set_page_config(page_title="🚦 Line Crossing Tracker", layout="wide")
st.title("🚦 People & Vehicle Line Crossing Detection with SORT")

# --- Load YOLOv8 Model ---
model = YOLO("yolov8m.pt")  # Change if needed
classnames = model.names

# --- Line Setup ---
line = [300, 350, 700, 350]  # Horizontal line from (300, 450) to (600, 450)
line_y = line[1]  # Since y1 == y2

# --- SORT Tracker ---
tracker = Sort(max_age=20)

# --- Logging ---
output_csv = "line_cross_log.csv"
if not os.path.exists(output_csv):
    with open(output_csv, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Timestamp', 'ID', 'Class', 'Crossing'])

# --- Upload Video ---
video_file = st.file_uploader("📤 Upload a video file", type=["mp4", "mov", "avi", "mkv"])
if video_file:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(video_file.read())
    cap = cv2.VideoCapture(tfile.name)

    stframe = st.empty()
    stats_box = st.empty()
    log_box = st.expander("📄 View Log Data")

    memory = {}
    crossed_ids = set()
    cross_people = 0
    cross_vehicles = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = []
        results = model(frame)[0]

        for box in results.boxes:
            cls_id = int(box.cls.item())
            cls_name = classnames[cls_id]

            if cls_name not in ["person", "car", "bus", "truck", "motorbike"]:
                continue

            x1b, y1b, x2b, y2b = map(int, box.xyxy[0])
            conf = float(box.conf)
            detections.append([x1b, y1b, x2b, y2b, conf])

        dets_np = np.array(detections)
        tracks = tracker.update(dets_np)

        # Draw the line
        cv2.line(frame, (line[0], line[1]), (line[2], line[3]), (0, 255, 255), 3)

        for track in tracks:
            x1, y1, x2, y2, track_id = map(int, track)
            cx = int((x1 + x2) / 2)
            cy = int(y2)  # Use bottom center

            # Get class name using center point (rough)
            cls_name = "unknown"
            for box in results.boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                    cls_id = int(box.cls.item())
                    cls_name = classnames[cls_id]
                    break

            color = (0, 255, 0) if cls_name == "person" else (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cvzone.putTextRect(frame, f"{cls_name} ID:{track_id}", (x1 + 5, y1 - 10), scale=0.7, thickness=1)

            # Crossing detection
            if track_id in memory:
                prev_cy = memory[track_id]
                if (prev_cy < line_y and cy >= line_y) or (prev_cy > line_y and cy <= line_y):
                    if track_id not in crossed_ids:
                        crossed_ids.add(track_id)
                        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        print(f"ID:{track_id} {cls_name} crossed line!")

                        with open(output_csv, mode='a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([timestamp, track_id, cls_name, "CROSSED"])

                        if cls_name == "person":
                            cross_people += 1
                        else:
                            cross_vehicles += 1

            memory[track_id] = cy

        # Display counts
        cvzone.putTextRect(frame, f"Crossed People: {cross_people}", (30, 40), scale=1, thickness=2, border=2)
        cvzone.putTextRect(frame, f"Crossed Vehicles: {cross_vehicles}", (30, 80), scale=1, thickness=2, border=2)

        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cv2.putText(frame, now, (frame.shape[1] - 350, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        stframe.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

    cap.release()

    if os.path.exists(output_csv):
        df = pd.read_csv(output_csv)
        stats_box.markdown(f"### ✅ Total Crossings Logged: **{len(df)}**")
        log_box.dataframe(df)