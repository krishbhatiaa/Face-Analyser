import cv2
import numpy as np
import mediapipe as mp

# ====================== MediaPipe Setup ======================

mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ====================== Geometry Helpers ======================

def landmarks_to_points(landmarks, img_shape):
    h, w, _ = img_shape
    return np.array([(int(lm.x * w), int(lm.y * h), lm.z) for lm in landmarks])

def dist(p1, p2):
    return np.linalg.norm(p1[:2] - p2[:2])

# ====================== Feature Extraction ======================

def extract_features(pts):
    IDX = {
        "CHIN": 152, "FOREHEAD": 10,
        "LEFT_CHEEK": 234, "RIGHT_CHEEK": 454,
        "LEFT_EYE_OUT": 33, "RIGHT_EYE_OUT": 263,
        "LEFT_EYE_IN": 133, "RIGHT_EYE_IN": 362,
        "NOSE_L": 97, "NOSE_R": 326, "NOSE_TIP": 1,
        "MOUTH_L": 61, "MOUTH_R": 291
    }

    face_h = dist(pts[IDX["FOREHEAD"]], pts[IDX["CHIN"]])
    face_w = dist(pts[IDX["LEFT_CHEEK"]], pts[IDX["RIGHT_CHEEK"]])

    eye_w = dist(pts[IDX["LEFT_EYE_OUT"]], pts[IDX["RIGHT_EYE_OUT"]])
    nose_w = dist(pts[IDX["NOSE_L"]], pts[IDX["NOSE_R"]])
    mouth_w = dist(pts[IDX["MOUTH_L"]], pts[IDX["MOUTH_R"]])

    cx = pts[IDX["NOSE_TIP"]][0]
    eye_sym = abs((cx - pts[IDX["LEFT_EYE_IN"]][0]) -
                  (pts[IDX["RIGHT_EYE_IN"]][0] - cx)) / face_w

    mouth_sym = abs((cx - pts[IDX["MOUTH_L"]][0]) -
                    (pts[IDX["MOUTH_R"]][0] - cx)) / face_w

    return {
        "ratio_h_w": face_h / face_w,
        "ratio_eye": eye_w / face_w,
        "ratio_nose": nose_w / face_w,
        "ratio_mouth": mouth_w / face_w,
        "eye_sym": eye_sym,
        "mouth_sym": mouth_sym
    }

# ====================== Soft Scoring ======================

def soft_score(val, mean, tol):
    return max(0.0, 1.0 - abs(val - mean) / tol)

def compute_score(feat):
    eye = soft_score(feat["ratio_eye"], 0.47, 0.15)
    nose = soft_score(feat["ratio_nose"], 0.30, 0.12)
    mouth = soft_score(feat["ratio_mouth"], 0.42, 0.18)
    sym = max(0.0, 1.0 - (feat["eye_sym"] + feat["mouth_sym"]))

    score = (
        30 * eye +
        25 * nose +
        25 * mouth +
        20 * sym
    )

    return int(np.clip(score, 0, 100))

# ====================== Feedback Generator ======================

def generate_feedback(feat):
    tips = []

    if feat["eye_sym"] > 0.02:
        tips.append("Keep head straight, center the camera")

    if feat["ratio_eye"] < 0.40:
        tips.append("Open eyes slightly or improve lighting")

    if feat["ratio_mouth"] < 0.32:
        tips.append("Relax jaw, avoid tight lips")

    if feat["ratio_nose"] > 0.38:
        tips.append("Move camera slightly farther")

    if not tips:
        tips.append("Peak geometry detected 😈")

    return tips[:3]

# ====================== Main Loop ======================

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera error")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = face_mesh.process(rgb)
        rgb.flags.writeable = True

        if res.multi_face_landmarks:
            lm = res.multi_face_landmarks[0]
            pts = landmarks_to_points(lm.landmark, frame.shape)
            feat = extract_features(pts)
            score = compute_score(feat)
            tips = generate_feedback(feat)

            mp_drawing.draw_landmarks(
                frame, lm,
                mp_face_mesh.FACEMESH_TESSELATION,
                None,
                mp_styles.get_default_face_mesh_tesselation_style()
            )

            cv2.putText(frame, f"FACE SCORE: {score}",
                        (20, 35), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            for i, tip in enumerate(tips):
                cv2.putText(frame, f"- {tip}",
                            (20, 70 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 220, 255), 2)

        cv2.imshow("God-Level Face Analyzer", frame)
        if cv2.waitKey(1) & 0xFF in [27, ord('q')]:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
