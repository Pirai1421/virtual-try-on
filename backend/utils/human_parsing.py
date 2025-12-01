import numpy as np
import cv2


def get_human_parsing(image):
    """
    Get human parsing map (segmentation of body parts)
    Returns a map with class labels for each pixel
    """
    try:
        h, w = image.shape[:2]
        
        # Create a simple parsing map based on image
        # In production, use a pre-trained model like ExtremeNet or LIP dataset model
        parsing = np.zeros((h, w), dtype=np.uint8)
        
        # Simple heuristic: upper body is torso, lower is legs
        parsing[:h//3, :] = 1  # Head
        parsing[h//3:2*h//3, :] = 4  # Torso (upper clothes area)
        parsing[2*h//3:, :] = 8  # Lower body
        
        # Add skin tone detection (simplified)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        parsing[skin_mask > 0] = 2  # Skin
        
        return parsing
    except Exception as e:
        print(f"Error in human parsing: {e}")
        h, w = image.shape[:2]
        return np.ones((h, w), dtype=np.uint8)


def create_agnostic_person(image, parsing):
    """
    Create agnostic person representation (person without upper clothes)
    """
    try:
        agnostic = image.copy()
        
        # Remove upper clothes (parsing class 4)
        upper_clothes_mask = (parsing == 4)
        
        # Inpaint or blur upper clothes region
        agnostic[upper_clothes_mask] = 0.5 * agnostic[upper_clothes_mask]
        
        return agnostic
    except Exception as e:
        print(f"Error creating agnostic person: {e}")
        return image


def get_cloth_mask(cloth_image):
    """
    Get cloth mask (foreground detection)
    Returns binary mask where cloth is 1 and background is 0
    """
    try:
        # Convert to grayscale
        if len(cloth_image.shape) == 3:
            gray = cv2.cvtColor(cloth_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = cloth_image
        
        # Simple thresholding - assumes white/light background
        _, mask = cv2.threshold(gray, 200, 1, cv2.THRESH_BINARY_INV)
        
        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask.astype(np.float32)
    except Exception as e:
        print(f"Error getting cloth mask: {e}")
        return np.ones((cloth_image.shape[0], cloth_image.shape[1]), dtype=np.float32)
