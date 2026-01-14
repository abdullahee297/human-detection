import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BaseOptions = python.BaseOptions
PoseLandmarker = vision.PoseLandmarker
PoseLandmarkerOptions = vision.PoseLandmarkerOptions
VisionRunningMode = vision.RunningMode

# Pose options
options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="pose_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=1
)

detector = PoseLandmarker.create_from_options(options)

# Pose connections for stickman
POSE_CONNECTIONS = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),   # Left arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),   # Right arm
    (11, 12),             # Shoulders
    (11, 23), (12, 24),   # Torso
    (23, 24),             # Hip
    (23, 25), (25, 27),   # Left leg
    (24, 26), (26, 28),   # Right leg
    (0, 11), (0, 12)      # Head to shoulders
]

cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(mp.ImageFormat.SRGB, rgb)

    result = detector.detect(mp_image)

    if result.pose_landmarks:
        h, w, _ = frame.shape
        landmarks = result.pose_landmarks[0]

        points = []
        for lm in landmarks:
            points.append((int(lm.x * w), int(lm.y * h)))

        # Draw stickman lines
        for start, end in POSE_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (0, 255, 0), 3)

        # Draw joints
        for x, y in points:
            cv2.circle(frame, (x, y), 5, (0, 0, 255), cv2.FILLED)

    cv2.imshow("Human Stickman Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
