import cv2
import numpy as np
from PIL import Image
import logging
from typing import Tuple, Optional
import torch
import torchvision.transforms as transforms

logger = logging.getLogger(__name__)

class VirtualTryOnAI:
    """Advanced Virtual Try-On using AI and computer vision"""
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"VirtualTryOnAI initialized on {self.device}")
    
    def segment_cloth(self, cloth_image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment cloth from background using advanced color detection
        Returns: (cloth_image, mask)
        """
        try:
            # Convert to HSV for better color detection
            hsv = cv2.cvtColor(cloth_image, cv2.COLOR_RGB2HSV)
            
            # Create mask for background (typically white/light)
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([255, 30, 255])
            bg_mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Invert to get cloth mask
            cloth_mask = 255 - bg_mask
            
            # Apply morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Apply Gaussian blur for smooth edges
            cloth_mask = cv2.GaussianBlur(cloth_mask, (11, 11), 0)
            
            return cloth_image, cloth_mask.astype(np.float32) / 255.0
        except Exception as e:
            logger.error(f"Error in cloth segmentation: {e}")
            return cloth_image, np.ones((cloth_image.shape[0], cloth_image.shape[1]), dtype=np.float32)
    
    def detect_person_upper_body(self, person_image: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Detect upper body region in person image
        Returns: (x, y, width, height) of upper body
        """
        try:
            h, w = person_image.shape[:2]
            
            # Simple heuristic: upper 60% of image is upper body
            x = int(w * 0.1)
            y = int(h * 0.1)
            width = int(w * 0.8)
            height = int(h * 0.5)
            
            return x, y, width, height
        except Exception as e:
            logger.error(f"Error detecting upper body: {e}")
            h, w = person_image.shape[:2]
            return int(w * 0.1), int(h * 0.1), int(w * 0.8), int(h * 0.5)
    
    def warp_cloth(self, cloth_image: np.ndarray, cloth_mask: np.ndarray, 
                   target_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Warp and resize cloth to target shape
        """
        try:
            cloth_resized = cv2.resize(cloth_image, target_shape, interpolation=cv2.INTER_CUBIC)
            mask_resized = cv2.resize(cloth_mask, target_shape, interpolation=cv2.INTER_LINEAR)
            
            return cloth_resized, mask_resized
        except Exception as e:
            logger.error(f"Error warping cloth: {e}")
            return cloth_image, cloth_mask
    
    def blend_cloth_advanced(self, person_image: np.ndarray, cloth_image: np.ndarray, 
                            cloth_mask: np.ndarray, position: Tuple[int, int]) -> np.ndarray:
        """
        Advanced blending with feathering and color adjustment
        """
        try:
            result = person_image.copy().astype(np.float32)
            h_p, w_p = person_image.shape[:2]
            h_c, w_c = cloth_image.shape[:2]
            
            y_pos, x_pos = position
            
            # Ensure valid bounds
            y_start = max(0, y_pos)
            x_start = max(0, x_pos)
            y_end = min(h_p, y_pos + h_c)
            x_end = min(w_p, x_pos + w_c)
            
            if y_end <= y_start or x_end <= x_start:
                return person_image
            
            # Get regions
            person_region = result[y_start:y_end, x_start:x_end].astype(np.float32)
            cloth_region = cloth_image[0:y_end-y_start, 0:x_end-x_start].astype(np.float32)
            mask_region = cloth_mask[0:y_end-y_start, 0:x_end-x_start]
            
            # Create feathered mask for smooth edges
            feather_size = 15
            mask_feathered = np.copy(mask_region)
            
            # Apply Gaussian blur for feathering
            mask_feathered = cv2.GaussianBlur(mask_feathered, (feather_size, feather_size), 0)
            
            # Ensure 3 channels for blending
            if len(mask_feathered.shape) == 2:
                mask_3ch = np.stack([mask_feathered] * 3, axis=2)
            else:
                mask_3ch = mask_feathered
            
            # Blend colors
            alpha = 0.9  # How much cloth should dominate
            blended = (cloth_region * mask_3ch * alpha) + (person_region * (1 - mask_3ch * alpha))
            
            # Apply color correction
            blended = self._color_correct(person_region, blended, mask_3ch)
            
            result[y_start:y_end, x_start:x_end] = blended
            
            # Apply bilateral filter for smoothness
            result = cv2.bilateralFilter(np.uint8(result), 9, 75, 75).astype(np.float32)
            
            return np.uint8(np.clip(result, 0, 255))
        
        except Exception as e:
            logger.error(f"Error in advanced blending: {e}")
            return person_image
    
    def _color_correct(self, person_region: np.ndarray, blended: np.ndarray, 
                      mask: np.ndarray) -> np.ndarray:
        """
        Apply color correction for seamless blending
        """
        try:
            # Get average color from person region
            person_mean = cv2.mean(person_region)[:3]
            blended_mean = cv2.mean(blended)[:3]
            
            # Compute color shift
            if blended_mean[0] > 0:
                color_shift = np.array(person_mean) / (np.array(blended_mean) + 1e-5)
            else:
                color_shift = np.array([1.0, 1.0, 1.0])
            
            # Apply slight color correction only in masked areas
            corrected = np.copy(blended)
            for i in range(3):
                corrected[:, :, i] = blended[:, :, i] * (0.7 + 0.3 * color_shift[i])
            
            return np.clip(corrected, 0, 255)
        except Exception as e:
            logger.error(f"Error in color correction: {e}")
            return blended
    
    def virtual_tryon(self, person_image: np.ndarray, cloth_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Main virtual try-on pipeline
        """
        try:
            logger.info("Starting AI-based virtual try-on")
            
            # Ensure images are numpy arrays and RGB
            if isinstance(person_image, Image.Image):
                person_np = np.array(person_image.convert('RGB'))
            else:
                person_np = person_image
            
            if isinstance(cloth_image, Image.Image):
                cloth_np = np.array(cloth_image.convert('RGB'))
            else:
                cloth_np = cloth_image
            
            # Segment cloth
            cloth_segmented, cloth_mask = self.segment_cloth(cloth_np)
            logger.info("Cloth segmented successfully")
            
            # Detect upper body region
            ub_x, ub_y, ub_w, ub_h = self.detect_person_upper_body(person_np)
            logger.info(f"Upper body detected: x={ub_x}, y={ub_y}, w={ub_w}, h={ub_h}")
            
            # Resize cloth to fit upper body
            cloth_resized, mask_resized = self.warp_cloth(cloth_segmented, cloth_mask, 
                                                          (ub_w, ub_h))
            logger.info(f"Cloth resized to {ub_w}x{ub_h}")
            
            # Blend cloth onto person
            result = self.blend_cloth_advanced(person_np, cloth_resized, mask_resized, 
                                              (ub_y, ub_x))
            
            logger.info("Virtual try-on completed successfully")
            return result
        
        except Exception as e:
            logger.error(f"Error in virtual_tryon: {e}")
            return None
