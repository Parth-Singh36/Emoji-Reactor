import cv2
import mediapipe as mp
import numpy as np
import imageio.v3 as iio


mp_pose = mp.solutions.pose
mp_face_mesh = mp.solutions.face_mesh


SMILE_THRESHOLD = 0.35
WINDOW_WIDTH, WINDOW_HEIGHT = 720, 450
EMOJI_WINDOW_SIZE = (WINDOW_WIDTH, WINDOW_HEIGHT)


def load_gif_frames(filename, size):
    """Load GIF and resize frames."""
    try:
        frames = iio.imread(filename)
        return [cv2.resize(frame, size) for frame in frames]
    except Exception as e:
        print(f" Error loading {filename}: {e}")
        return [np.zeros((size[1], size[0], 3), dtype=np.uint8)]


crying_frames = load_gif_frames("crying.gif", EMOJI_WINDOW_SIZE)
laughing_frames = load_gif_frames("hahaha.gif", EMOJI_WINDOW_SIZE)
thinking_frames = load_gif_frames("thinking.gif", EMOJI_WINDOW_SIZE)
yawning_frames = load_gif_frames("yawning.gif", EMOJI_WINDOW_SIZE)

blank_frame = np.zeros((WINDOW_HEIGHT, WINDOW_WIDTH, 3), dtype=np.uint8)


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print(" Error: Could not open webcam.")
    exit()

cv2.namedWindow('Camera Feed', cv2.WINDOW_NORMAL)
cv2.namedWindow('Emoji Output', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Camera Feed', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.resizeWindow('Emoji Output', WINDOW_WIDTH, WINDOW_HEIGHT)
cv2.moveWindow('Camera Feed', 100, 100)
cv2.moveWindow('Emoji Output', WINDOW_WIDTH + 150, 100)

print(" Starting Emoji Reactor (Improved Eye/Mouth Detection)...")
print(" Controls:")
print("   - Hands near eyes → Crying ")
print("   - One hand on mouth → Yawning ")
print("   - Smile → Laughing ")
print("   - Neutral face → Thinking ")
print("   - Press 'q' to quit")

frame_index = 0
last_state = None

def distance(a, b):
    return np.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose, \
     mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5) as face_mesh:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        results_pose = pose.process(rgb)
        results_face = face_mesh.process(rgb)

        current_state = "NEUTRAL"

        if results_pose.pose_landmarks and results_face.multi_face_landmarks:
            lm = results_pose.pose_landmarks.landmark
            face = results_face.multi_face_landmarks[0].landmark

            
            left_wrist = lm[mp_pose.PoseLandmark.LEFT_WRIST]
            right_wrist = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
            left_eye = face[159]   
            right_eye = face[386]  
            mouth_center = face[13]  
            nose = face[1]  

            
            dist_left_eye = distance(left_wrist, left_eye)
            dist_right_eye = distance(right_wrist, right_eye)

            
            hands_near_eyes = (
                dist_left_eye < 0.12 and dist_right_eye < 0.12
            )

            if hands_near_eyes:
                current_state = "CRYING"

            else:
                
                dist_left_mouth = distance(left_wrist, mouth_center)
                dist_right_mouth = distance(right_wrist, mouth_center)

                if (dist_left_mouth < 0.10 and dist_right_mouth > 0.25) or \
                   (dist_right_mouth < 0.10 and dist_left_mouth > 0.25):
                    current_state = "YAWNING"

        
        if current_state not in ["CRYING", "YAWNING"]:
            if results_face.multi_face_landmarks:
                for face_landmarks in results_face.multi_face_landmarks:
                    left_corner = face_landmarks.landmark[291]
                    right_corner = face_landmarks.landmark[61]
                    upper_lip = face_landmarks.landmark[13]
                    lower_lip = face_landmarks.landmark[14]

                    mouth_width = np.linalg.norm(
                        np.array([right_corner.x, right_corner.y]) -
                        np.array([left_corner.x, left_corner.y])
                    )
                    mouth_height = np.linalg.norm(
                        np.array([lower_lip.x, lower_lip.y]) -
                        np.array([upper_lip.x, upper_lip.y])
                    )

                    if mouth_width > 0:
                        ratio = mouth_height / mouth_width
                        if ratio > SMILE_THRESHOLD:
                            current_state = "SMILING"
                        else:
                            current_state = "NEUTRAL"

       
        if current_state == "CRYING":
            frames = crying_frames
            emoji_name = "CRYING"
        elif current_state == "YAWNING":
            frames = yawning_frames
            emoji_name = "YAWNING"
        elif current_state == "SMILING":
            frames = laughing_frames
            emoji_name = "SMILING"
        else:
            frames = thinking_frames
            emoji_name = "NEUTRAL"

        
        if current_state != last_state:
            print(f" State changed → {emoji_name}")
            last_state = current_state

        
        emoji_frame = frames[frame_index % len(frames)]
        frame_index += 1

        display_frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        camera_resized = cv2.resize(display_frame, (WINDOW_WIDTH, WINDOW_HEIGHT))

        cv2.putText(camera_resized, f'STATE: {emoji_name}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(camera_resized, 'Press "q" to quit', (10, WINDOW_HEIGHT - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Camera Feed', camera_resized)
        cv2.imshow('Emoji Output', emoji_frame)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

print(" Shutting down...")
cap.release()
cv2.destroyAllWindows()
print(" Closed successfully!")
