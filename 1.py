import cv2
import mediapipe as mp
import numpy as np
import random
import time

# ============== WINDOW (FULL SCREEN) ==============
cv2.namedWindow("Gesture Car Game", cv2.WINDOW_NORMAL)
cv2.setWindowProperty("Gesture Car Game",
                      cv2.WND_PROP_FULLSCREEN,
                      cv2.WINDOW_FULLSCREEN)

# ============== GAME SETTINGS =====================
GAME_W = 1280
GAME_H = 720

car_width = 80
car_height = 140
car_y = GAME_H - car_height - 30

lane_positions = [
    GAME_W // 6,        # left lane center
    GAME_W // 2,        # middle lane center
    5 * GAME_W // 6     # right lane center
]

current_lane = 1
player_x = lane_positions[current_lane]

obstacles = []
obstacle_width = 80
obstacle_height = 140
obstacle_speed_min = 6
obstacle_speed_max = 11
spawn_interval = 0.8   # seconds

last_spawn_time = time.time()
score = 0
game_over = False
SMOOTHING = 0.20

# ============== MEDIAPIPE SETUP ===================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ============== GAME FUNCTIONS ====================

def spawn_obstacle():
    """Create a new enemy car in random lane."""
    lane_index = random.randint(0, 2)
    x = lane_positions[lane_index] - obstacle_width // 2
    speed = random.randint(obstacle_speed_min, obstacle_speed_max)
    obstacles.append({"x": x, "y": -obstacle_height, "speed": speed})


def move_obstacles():
    """Move all obstacles down & update score."""
    global score
    remove_list = []
    for i, obs in enumerate(obstacles):
        obs["y"] += obs["speed"]
        if obs["y"] > GAME_H:
            remove_list.append(i)
            score += 1
    for i in reversed(remove_list):
        obstacles.pop(i)


def check_collision():
    """Check if player's car hits any obstacle."""
    px1 = player_x - car_width // 2
    py1 = car_y
    px2 = player_x + car_width // 2
    py2 = car_y + car_height

    for obs in obstacles:
        ox1 = obs["x"]
        oy1 = obs["y"]
        ox2 = obs["x"] + obstacle_width
        oy2 = obs["y"] + obstacle_height

        if not (px2 < ox1 or px1 > ox2 or py2 < oy1 or py1 > oy2):
            return True
    return False


def draw_frame(camera_small):
    """Draw road, car, obstacles, score, instructions, camera preview."""
    frame = np.zeros((GAME_H, GAME_W, 3), dtype=np.uint8)
    frame[:] = (40, 40, 40)  # road color

    # lane lines
    for x in [GAME_W // 3, 2 * GAME_W // 3]:
        cv2.line(frame, (x, 0), (x, GAME_H), (220, 220, 220), 6)

    # obstacles
    for obs in obstacles:
        cv2.rectangle(frame,
                      (int(obs["x"]), int(obs["y"])),
                      (int(obs["x"] + obstacle_width),
                       int(obs["y"] + obstacle_height)),
                      (0, 120, 255), -1)

    # player car
    cv2.rectangle(frame,
                  (int(player_x - car_width // 2), car_y),
                  (int(player_x + car_width // 2), car_y + car_height),
                  (50, 255, 50), -1)

    # score
    cv2.putText(frame, f"SCORE : {score}",
                (40, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 2,
                (255, 255, 255), 4)

    # gesture instructions
    base_y = GAME_H - 120
    cv2.putText(frame, "1 finger  = LEFT",
                (40, base_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 0), 2)
    cv2.putText(frame, "2-3 fingers = STRAIGHT",
                (40, base_y + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 0), 2)
    cv2.putText(frame, "4+ fingers = RIGHT",
                (40, base_y + 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 0), 2)

    # camera preview (top-left)
    h, w, _ = camera_small.shape
    frame[20:20 + h, 20:20 + w] = camera_small

    # game-over text
    if game_over:
        cv2.putText(frame, "GAME OVER",
                    (GAME_W // 2 - 260, GAME_H // 2 - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2,
                    (0, 100, 255), 6)
        cv2.putText(frame, "PRESS 'R' TO RESTART",
                    (GAME_W // 2 - 360, GAME_H // 2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3,
                    (255, 255, 255), 3)

    return frame


def count_fingers(hand_landmarks):
    """Return how many fingers are up (ignore thumb)."""
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    count = 0
    for tip, pip in zip(tip_ids, pip_ids):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            count += 1
    return count


# ============== MAIN LOOP ========================

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not available")
    raise SystemExit

print("Controls:")
print("  1 finger  -> LEFT lane")
print("  2-3 fingers -> MIDDLE lane")
print("  4+ fingers  -> RIGHT lane")
print("  Q = quit, R = restart")

while True:
    ret, camera = cap.read()
    if not ret:
        break

    camera = cv2.flip(camera, 1)
    rgb = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    # ---- gesture & landmarks ----
    if result.multi_hand_landmarks and not game_over:
        lm = result.multi_hand_landmarks[0]
        fingers = count_fingers(lm)

        if fingers == 1:
            current_lane = 0
        elif fingers in (2, 3):
            current_lane = 1
        elif fingers >= 4:
            current_lane = 2

        mp_drawing.draw_landmarks(
            camera, lm, mp_hands.HAND_CONNECTIONS
        )
        cv2.putText(camera, f"Fingers: {fingers}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2)

    # resize AFTER drawing, so lines appear in preview too
    camera_small = cv2.resize(camera, (260, 190))

    # smooth lane change
    desired_x = lane_positions[current_lane]
    player_x = int((1 - SMOOTHING) * player_x + SMOOTHING * desired_x)

    # spawn + move obstacles
    if time.time() - last_spawn_time >= spawn_interval and not game_over:
        spawn_obstacle()
        last_spawn_time = time.time()

    if not game_over:
        move_obstacles()
        if check_collision():
            game_over = True

    # draw everything
    frame = draw_frame(camera_small)
    cv2.imshow("Gesture Car Game", frame)

    # keyboard controls
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

    if key == ord('r') and game_over:
        obstacles.clear()
        score = 0
        game_over = False
        current_lane = 1
        player_x = lane_positions[current_lane]
        last_spawn_time = time.time()

cap.release()
cv2.destroyAllWindows()