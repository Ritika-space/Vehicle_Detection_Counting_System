#to draw your zone
import cv2
video_path = "schl.mov"

cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()
if not ret:
    print("Could not read video frame")
    exit()

points = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))
        print(f"Clicked: X:{x} Y:{y}")
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
        if len(points) == 2:
            cv2.line(frame, points[0], points[1], (0, 255, 255), 2)
        cv2.imshow("Click Frame", frame)

cv2.imshow("Click Frame", frame)
cv2.setMouseCallback("Click Frame", click_event)

print("Click two points for the diagonal line.")
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"Your diagonal line: P1={points[0]} P2={points[1]}")