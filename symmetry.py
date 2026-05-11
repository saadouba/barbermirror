import numpy as np

class SymmetryAnalyzer:
    def __init__(self):
        # MediaPipe FaceMesh landmark indices for symmetry comparison
        # Left side vs Right side pairs
        
        # Jawline and Beard area (approximate indices)
        self.beard_pairs = [
            (58, 288),   # Cheek bone area
            (172, 397),  # Mid cheek
            (136, 365),  # Lower cheek
            (150, 379),  # Jaw angle
            (149, 378),  # Lower jaw
            (176, 400),  # Near chin
            (148, 377),  # Chin side
        ]
        
        # Hairline, Temples, and Sideburns
        self.hair_pairs = [
            (21, 251),   # Upper temples
            (54, 284),   # Mid temples
            (103, 332),  # Hairline corners
            (127, 356),  # Sideburn top
            (234, 454),  # Sideburn mid
            (93, 323),   # Sideburn bottom
        ]
        
        # Midline points to define the face center axis
        self.midline_indices = [1, 4, 168, 197, 10, 152]

    def calculate_symmetry(self, landmarks, image_width, image_height):
        """
        Calculates symmetry scores and identifies problem areas.
        landmarks: MediaPipe face landmarks
        """
        points = np.array([(lm.x * image_width, lm.y * image_height) for lm in landmarks.landmark])
        
        # Define the vertical center line using midline points
        midline_pts = points[self.midline_indices]
        # Simple linear fit for the midline (x = my + c)
        y_coords = midline_pts[:, 1]
        x_coords = midline_pts[:, 0]
        
        # If the face is tilted, we should ideally rotate it, but for a mirror app, 
        # we can assume the user is mostly upright. 
        # We'll use the average X of midline points as the center axis for simplicity
        center_x = np.mean(x_coords)
        
        beard_score, beard_issues = self._analyze_group(points, self.beard_pairs, center_x, "beard")
        hair_score, hair_issues = self._analyze_group(points, self.hair_pairs, center_x, "hair")
        
        return {
            "beard_score": beard_score,
            "hair_score": hair_score,
            "issues": beard_issues + hair_issues
        }

    def _analyze_group(self, points, pairs, center_x, group_name):
        diffs = []
        issues = []
        
        for left_idx, right_idx in pairs:
            left_pt = points[left_idx]
            right_pt = points[right_idx]
            
            # Distance from center axis
            left_dist = abs(left_pt[0] - center_x)
            right_dist = abs(right_pt[0] - center_x)
            
            # Vertical difference
            v_diff = left_pt[1] - right_pt[1]
            
            # Horizontal symmetry (distance from center)
            h_diff = abs(left_dist - right_dist)
            
            # Normalize diff by face width (approximate)
            face_width = abs(points[234][0] - points[454][0])
            norm_diff = (h_diff + abs(v_diff)) / face_width
            diffs.append(norm_diff)
            
            # Identify specific issues if difference is significant
            threshold = 0.05 # 5% of face width
            if abs(v_diff) / face_width > threshold:
                side = "left" if v_diff > 0 else "right"
                other_side = "right" if side == "left" else "left"
                
                if group_name == "hair":
                    if left_idx in [127, 234, 93]: # Sideburn area
                        issues.append(f"{side} sideburn lower than {other_side}")
                else:
                    if left_idx in [150, 149, 176]: # Jaw/Beard area
                        issues.append(f"{group_name} uneven on {side} jaw")

        # Calculate score: 100% is perfect symmetry
        avg_diff = np.mean(diffs) if diffs else 0
        score = max(0, 100 - (avg_diff * 500)) # Scale factor to make it sensitive
        
        return round(score), list(set(issues)) # Unique issues
