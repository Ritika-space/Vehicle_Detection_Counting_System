from ultralytics import YOLO
import cv2
import os
from datetime import datetime
import csv

# === CONFIG ===
video_path = "schl.mov"
model_path = "yolov8m.pt"  # Use medium or large model for stability

# Diagonal line points — from your click tool
P1 = (14, 152)
P2 = (1549, 1070)

# Calculate line slope & intercept
x1, y1 = P1
x2, y2 = P2
m = (y2 - y1) / (x2 - x1)
b = y1 - m * x1

print(f"Diagonal line: y = {m:.4f}x + {b:.2f}")

# === OUTPUT ===
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = f"output_{timestamp}"
os.makedirs(output_dir, exist_ok=True)
log_path = os.path.join(output_dir, "log.csv")

# === YOLO ===
model = YOLO(model_path)

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"Cannot open video: {video_path}")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# === Video writer ===
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out_path = os.path.join(output_dir, "output.mp4")
out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

# === Tracking memory ===
object_memory = {}

# === Counts ===
cross_people = 0
cross_vehicles = 0

# === CSV log ===
logfile = open(log_path, mode='w', newline='')
writer = csv.writer(logfile)
writer.writerow(['Timestamp', 'ID', 'Class', 'Crossing'])

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO tracking
    results = model.track(frame, persist=True, tracker="botsort.yaml", conf=0.3)[0]

    # Draw the diagonal line
    cv2.line(frame, P1, P2, (0, 255, 255), 2)

    for box in results.boxes:
        cls_id = int(box.cls.item())
        cls_name = model.names[cls_id]

        if cls_name not in ["person", "car", "bus", "truck", "motorbike"]: #can add vehicles accordingly as per requirements
            continue

        x1b, y1b, x2b, y2b = map(int, box.xyxy[0])
        id = int(box.id.item()) if box.id is not None else None
        if id is None:
            continue

        # Center X, Bottom Y
        cx = int((x1b + x2b) / 2)
        cy = int(y2b)

        color = (0, 255, 0) if cls_name == "person" else (255, 0, 0)
        cv2.rectangle(frame, (x1b, y1b), (x2b, y2b), color, 2)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
        cv2.putText(frame, f"{cls_name} ID:{id}", (x1b, y1b - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Calculate side of the line
        side = cy - (m * cx + b)

        if id in object_memory:
            prev_side = object_memory[id]
            if prev_side * side < 0:
                # They crossed the line
                print(f"ID:{id} {cls_name} crossed diagonal!")

                log_row = [datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                           id, cls_name, "CROSSED"]
                writer.writerow(log_row)

                if cls_name == "person":
                    cross_people += 1
                else:
                    cross_vehicles += 1

        # Store current side
        object_memory[id] = side

    # Overlay counts
    cv2.putText(frame, f"Crossed People: {cross_people}",
                (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Crossed Vehicles: {cross_vehicles}",
                (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    # Add timestamp
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cv2.putText(frame, current_time, (width - 400, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    out.write(frame)
    cv2.imshow("Diagonal Gate Monitor", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
logfile.close()
cv2.destroyAllWindows()

print(f"\n✅ Done! Annotated video: {out_path}")
print(f"✅ Log CSV: {log_path}")