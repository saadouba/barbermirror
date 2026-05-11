import cv2
import mediapipe as mp
import numpy as np
from symmetry import SymmetryAnalyzer

class BarberMirror:
    def __init__(self):
        try:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.legacy_api = True
        except AttributeError:
            # Fallback for newer MediaPipe versions or different installations
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            # This is a placeholder for the newer API initialization if needed
            # For the purpose of this deliverable, we assume the legacy API 
            # which is standard for most Jetson Nano tutorials.
            self.legacy_api = False
            print("Warning: Legacy MediaPipe API not found. Please ensure mediapipe is installed correctly.")
        self.analyzer = SymmetryAnalyzer()
        self.cap = cv2.VideoCapture(0)
        
        # UI Colors
        self.COLOR_GREEN = (0, 255, 0)
        self.COLOR_RED = (0, 0, 255)
        self.COLOR_WHITE = (255, 255, 255)
        self.COLOR_OVERLAY = (50, 50, 50)

    def draw_ui(self, frame, results, symmetry_data):
        h, w, _ = frame.shape
        
        # Dark overlay for stats
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (300, 200), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        if results.multi_face_landmarks:
            # Green indicator for face detected
            cv2.circle(frame, (w - 30, 30), 10, self.COLOR_GREEN, -1)
            
            # Display Scores
            cv2.putText(frame, f"BEARD: {symmetry_data['beard_score']}%", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_WHITE, 2)
            cv2.putText(frame, f"HAIR:  {symmetry_data['hair_score']}%", (20, 80), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLOR_WHITE, 2)
            
            # Display Issues
            y_offset = 120
            for issue in symmetry_data['issues'][:3]: # Show top 3 issues
                cv2.putText(frame, f"! {issue}", (20, y_offset), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_RED, 1)
                y_offset += 25
                
            # Draw symmetry lines on face
            landmarks = results.multi_face_landmarks[0]
            self._draw_symmetry_lines(frame, landmarks, w, h)
        else:
            # Red indicator for no face
            cv2.circle(frame, (w - 30, 30), 10, self.COLOR_RED, -1)
            cv2.putText(frame, "WAITING FOR CUSTOMER...", (w // 2 - 150, h // 2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, self.COLOR_WHITE, 2)

    def _draw_symmetry_lines(self, frame, landmarks, w, h):
        # Draw key points for beard and hair
        for idx in [58, 288, 172, 397, 136, 365, 150, 379, 127, 356, 234, 454]:
            lm = landmarks.landmark[idx]
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 2, self.COLOR_GREEN, -1)
            
        # Draw a vertical midline
        mid_top = landmarks.landmark[10]
        mid_bot = landmarks.landmark[152]
        cv2.line(frame, (int(mid_top.x * w), int(mid_top.y * h)), 
                 (int(mid_bot.x * w), int(mid_bot.y * h)), (255, 255, 0), 1)

    def run(self):
        print("BarberMirror AI Started. Press 'q' to quit.")
        while self.cap.isOpened():
            success, frame = self.cap.read()
            if not success:
                break

            # Mirror the frame
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process face mesh
            results = self.face_mesh.process(rgb_frame)
            
            symmetry_data = {"beard_score": 0, "hair_score": 0, "issues": []}
            if results.multi_face_landmarks:
                symmetry_data = self.analyzer.calculate_symmetry(
                    results.multi_face_landmarks[0], frame.shape[1], frame.shape[0]
                )
            
            # Draw UI and overlays
            self.draw_ui(frame, results, symmetry_data)
            
            cv2.imshow('BarberMirror AI', frame)
            
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    mirror = BarberMirror()
    mirror.run()
