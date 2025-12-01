import numpy as np
import cv2


def get_pose_keypoints(image):
    """
    Estimate pose keypoints from image
    Returns 18 keypoints in (x, y) format
    """
    try:
        h, w = image.shape[:2]
        
        # Create dummy keypoints - in production, use OpenPose or similar
        # Keypoint indices: 0-nose, 1-neck, 2-Rshoulder, 3-Relbow, 4-Rwrist,
        # 5-Lshoulder, 6-Lelbow, 7-Lwrist, 8-Rhip, 9-Rknee, 10-Rankle,
        # 11-Lhip, 12-Lknee, 13-Lankle, 14-Reye, 15-Leye, 16-Rear, 17-Lear
        
        keypoints = np.array([
            [w/2, h/4],      # 0: nose
            [w/2, h/3],      # 1: neck
            [w/2 + w/8, h/3 + h/12],   # 2: Rshoulder
            [w/2 + w/6, h/2 - h/6],    # 3: Relbow
            [w/2 + w/5, h/2],          # 4: Rwrist
            [w/2 - w/8, h/3 + h/12],   # 5: Lshoulder
            [w/2 - w/6, h/2 - h/6],    # 6: Lelbow
            [w/2 - w/5, h/2],          # 7: Lwrist
            [w/2 + w/12, h/2 + h/8],   # 8: Rhip
            [w/2 + w/12, h/2 + h/3],   # 9: Rknee
            [w/2 + w/10, h - h/12],    # 10: Rankle
            [w/2 - w/12, h/2 + h/8],   # 11: Lhip
            [w/2 - w/12, h/2 + h/3],   # 12: Lknee
            [w/2 - w/10, h - h/12],    # 13: Lankle
            [w/2 + w/16, h/6],         # 14: Reye
            [w/2 - w/16, h/6],         # 15: Leye
            [w/2 + w/10, h/8],         # 16: Rear
            [w/2 - w/10, h/8],         # 17: Lear
        ], dtype=np.float32)
        
        return keypoints
    except Exception as e:
        print(f"Error in pose estimation: {e}")
        return np.zeros((18, 2), dtype=np.float32)


def keypoints_to_heatmap(keypoints, image_shape):
    """
    Convert keypoints to heatmap
    Returns heatmap with 18 channels (one per keypoint)
    """
    h, w = image_shape
    heatmap = np.zeros((18, h, w), dtype=np.float32)
    
    for i, (x, y) in enumerate(keypoints):
        x, y = int(x), int(y)
        if 0 <= x < w and 0 <= y < h:
            # Create gaussian around keypoint
            y_min = max(0, y - 5)
            y_max = min(h, y + 5)
            x_min = max(0, x - 5)
            x_max = min(w, x + 5)
            
            yy, xx = np.meshgrid(np.arange(y_min, y_max), np.arange(x_min, x_max), indexing='ij')
            gaussian = np.exp(-((xx - x)**2 + (yy - y)**2) / 50.0)
            heatmap[i, y_min:y_max, x_min:x_max] = gaussian
    
    return heatmap
