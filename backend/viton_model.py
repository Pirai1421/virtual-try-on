import torch
import torch.nn as nn
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import cv2
import logging
import os
from networks.viton_generator import TryOnModule
from utils.pose_estimation import get_pose_keypoints, keypoints_to_heatmap
from utils.human_parsing import get_human_parsing, create_agnostic_person, get_cloth_mask

logger = logging.getLogger(__name__)

class VITONModel:
    def __init__(self, checkpoint_path='checkpoints/viton_model.pth', image_size=(192, 256)):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size  # (width, height)
        
        logger.info(f"Initializing VITON model on device: {self.device}")
        
        # Initialize the model
        self.model = TryOnModule()
        
        # Load pretrained weights if available
        self.load_checkpoint(checkpoint_path)
        
        self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size[::-1]),  # PIL expects (height, width)
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        
        self.to_tensor = transforms.ToTensor()
        
    def load_checkpoint(self, checkpoint_path):
        """Load model weights from checkpoint"""
        try:
            if os.path.exists(checkpoint_path):
                if torch.cuda.is_available():
                    checkpoint = torch.load(checkpoint_path)
                else:
                    checkpoint = torch.load(checkpoint_path, map_location='cpu')
                
                if 'model_state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
                
                logger.info(f"Loaded VITON model weights from {checkpoint_path}")
            else:
                logger.warning(f"Checkpoint not found at {checkpoint_path}. Using random weights.")
        except Exception as e:
            logger.error(f"Error loading checkpoint: {e}")
            logger.info("Continuing with random initialization")
    
    def preprocess_images(self, person_image, cloth_image):
        """Preprocess person and cloth images"""
        try:
            # Ensure images are PIL Images
            if isinstance(person_image, np.ndarray):
                person_image = Image.fromarray(person_image)
            if isinstance(cloth_image, np.ndarray):
                cloth_image = Image.fromarray(cloth_image)
            
            # Resize images
            person_image = person_image.resize(self.image_size, Image.LANCZOS)
            cloth_image = cloth_image.resize(self.image_size, Image.LANCZOS)
            
            # Convert back to numpy for processing
            person_np = np.array(person_image)
            cloth_np = np.array(cloth_image)
            
            return person_np, cloth_np
            
        except Exception as e:
            logger.error(f"Error preprocessing images: {e}")
            return None, None
    
    def create_person_representation(self, person_image):
        """Create person representation including pose and parsing"""
        try:
            # Get pose keypoints
            keypoints = get_pose_keypoints(person_image)
            pose_heatmap = keypoints_to_heatmap(keypoints, person_image.shape[:2])
            
            # Get human parsing
            parsing = get_human_parsing(person_image)
            
            # Create agnostic person (without upper clothes)
            agnostic_person = create_agnostic_person(person_image, parsing)
            
            # Convert to tensors
            agnostic_tensor = self.transform(Image.fromarray(agnostic_person))
            pose_tensor = torch.from_numpy(pose_heatmap).float()
            
            # Create parsing one-hot encoding (simplified)
            parsing_tensor = torch.zeros(20, *person_image.shape[:2])
            for i in range(20):
                parsing_tensor[i] = torch.from_numpy((parsing == i).astype(np.float32))
            
            # Resize parsing tensor to match image size
            parsing_tensor = torch.nn.functional.interpolate(
                parsing_tensor.unsqueeze(0), 
                size=self.image_size[::-1], 
                mode='nearest'
            ).squeeze(0)
            
            # Resize pose tensor
            pose_tensor = torch.nn.functional.interpolate(
                pose_tensor.unsqueeze(0), 
                size=self.image_size[::-1], 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
            
            # Combine all person representations
            person_representation = torch.cat([
                agnostic_tensor,  # 3 channels
                pose_tensor,      # 18 channels  
                parsing_tensor[:4]  # 4 channels (simplified parsing)
            ], dim=0)  # Total: 25 channels
            
            return person_representation
            
        except Exception as e:
            logger.error(f"Error creating person representation: {e}")
            return None
    
    def prepare_cloth(self, cloth_image):
        """Prepare cloth image and mask"""
        try:
            # Get cloth mask
            cloth_mask = get_cloth_mask(cloth_image)
            
            # Convert cloth to tensor
            cloth_tensor = self.transform(Image.fromarray(cloth_image))
            
            # Convert mask to tensor and resize
            mask_tensor = torch.from_numpy(cloth_mask).float().unsqueeze(0)
            mask_tensor = torch.nn.functional.interpolate(
                mask_tensor.unsqueeze(0), 
                size=self.image_size[::-1], 
                mode='bilinear', 
                align_corners=False
            ).squeeze(0)
            
            return cloth_tensor, mask_tensor
            
        except Exception as e:
            logger.error(f"Error preparing cloth: {e}")
            return None, None
    
    def virtual_tryon(self, person_image, cloth_image):
        """Perform virtual try-on using improved warping"""
        try:
            # Use the warping-based approach which works better than simple overlay
            return self.warp_cloth_onto_person(person_image, cloth_image)
                
        except Exception as e:
            logger.error(f"Error in VITON virtual try-on: {e}")
            return self.fallback_tryon(person_image, cloth_image)
    
    def warp_cloth_onto_person(self, person_image, cloth_image):
        """Warp cloth onto person using optical flow and geometric transformation"""
        try:
            logger.info("Using warping-based virtual try-on")
            
            # Ensure numpy arrays
            if isinstance(person_image, Image.Image):
                person_np = cv2.cvtColor(np.array(person_image), cv2.COLOR_RGB2BGR)
            else:
                person_np = cv2.cvtColor(person_image, cv2.COLOR_RGB2BGR) if person_image.shape[2] == 3 else person_image
                
            if isinstance(cloth_image, Image.Image):
                cloth_np = cv2.cvtColor(np.array(cloth_image), cv2.COLOR_RGB2BGR)
            else:
                cloth_np = cv2.cvtColor(cloth_image, cv2.COLOR_RGB2BGR) if cloth_image.shape[2] == 3 else cloth_image
            
            h_p, w_p = person_np.shape[:2]
            h_c, w_c = cloth_np.shape[:2]
            
            # Remove cloth background using HSV thresholding
            cloth_hsv = cv2.cvtColor(cloth_np, cv2.COLOR_BGR2HSV)
            
            # Define range for white background
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([255, 25, 255])
            background_mask = cv2.inRange(cloth_hsv, lower_white, upper_white)
            cloth_mask = 255 - background_mask
            
            # Clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_CLOSE, kernel)
            cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_OPEN, kernel)
            cloth_mask = cv2.GaussianBlur(cloth_mask, (9, 9), 0)
            
            # Find contours in cloth
            contours, _ = cv2.findContours(cloth_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) == 0:
                return self.fallback_tryon(person_image, cloth_image)
            
            # Get the largest contour (cloth)
            largest_contour = max(contours, key=cv2.contourArea)
            x_c, y_c, w_c_box, h_c_box = cv2.boundingRect(largest_contour)
            
            # Extract cloth region with padding
            padding = 10
            x_c = max(0, x_c - padding)
            y_c = max(0, y_c - padding)
            w_c_box = min(w_c_box + 2 * padding, w_c - x_c)
            h_c_box = min(h_c_box + 2 * padding, h_c - y_c)
            
            cloth_region = cloth_np[y_c:y_c+h_c_box, x_c:x_c+w_c_box]
            cloth_mask_region = cloth_mask[y_c:y_c+h_c_box, x_c:x_c+w_c_box]
            
            # Resize cloth to fit person's torso
            target_cloth_height = int(h_p * 0.45)
            aspect_ratio = cloth_region.shape[1] / cloth_region.shape[0]
            target_cloth_width = int(target_cloth_height * aspect_ratio)
            
            # Make sure cloth fits within person width
            if target_cloth_width > w_p * 0.9:
                target_cloth_width = int(w_p * 0.9)
                target_cloth_height = int(target_cloth_width / aspect_ratio)
            
            cloth_resized = cv2.resize(cloth_region, (target_cloth_width, target_cloth_height), interpolation=cv2.INTER_CUBIC)
            cloth_mask_resized = cv2.resize(cloth_mask_region, (target_cloth_width, target_cloth_height), interpolation=cv2.INTER_LINEAR)
            
            # Position cloth on person (torso area)
            y_pos = int(h_p * 0.15)  # Neck area
            x_pos = int((w_p - target_cloth_width) / 2)  # Center
            
            # Create output image
            result = person_np.copy().astype(np.float32)
            
            # Ensure bounds
            y_pos = max(0, min(y_pos, h_p - target_cloth_height))
            x_pos = max(0, min(x_pos, w_p - target_cloth_width))
            
            y_end = min(y_pos + target_cloth_height, h_p)
            x_end = min(x_pos + target_cloth_width, w_p)
            
            # Extract actual regions to blend
            cloth_h_actual = y_end - y_pos
            cloth_w_actual = x_end - x_pos
            
            if cloth_h_actual > 0 and cloth_w_actual > 0:
                cloth_blend = cloth_resized[:cloth_h_actual, :cloth_w_actual].astype(np.float32)
                cloth_mask_blend = cloth_mask_resized[:cloth_h_actual, :cloth_w_actual].astype(np.float32) / 255.0
                
                # Apply morphological operations on mask for smooth edges
                cloth_mask_blend = cv2.GaussianBlur(cloth_mask_blend, (7, 7), 0)
                
                # Blend with feathering
                person_region = result[y_pos:y_end, x_pos:x_end].astype(np.float32)
                
                # Create 3-channel mask
                mask_3ch = np.stack([cloth_mask_blend] * 3, axis=2)
                
                # Smooth blending
                blended = cloth_blend * mask_3ch + person_region * (1 - mask_3ch)
                result[y_pos:y_end, x_pos:x_end] = blended
            
            # Apply bilateral filter for smooth results
            result_uint8 = np.uint8(np.clip(result, 0, 255))
            result_uint8 = cv2.bilateralFilter(result_uint8, 9, 75, 75)
            
            # Convert back to RGB
            result_rgb = cv2.cvtColor(result_uint8, cv2.COLOR_BGR2RGB)
            
            return result_rgb
            
        except Exception as e:
            logger.error(f"Error in warp_cloth_onto_person: {e}")
            return self.fallback_tryon(person_image, cloth_image)
    
    def improved_fallback_tryon(self, person_image, cloth_image):
        """Enhanced virtual try-on using advanced image processing"""
        try:
            logger.info("Using advanced image processing for virtual try-on")
            
            # Ensure numpy arrays
            if isinstance(person_image, Image.Image):
                person_np = np.array(person_image)
            else:
                person_np = person_image
                
            if isinstance(cloth_image, Image.Image):
                cloth_np = np.array(cloth_image)
            else:
                cloth_np = cloth_image
            
            h, w = person_np.shape[:2]
            
            # Step 1: Remove background from cloth image
            cloth_np_rgb = cv2.cvtColor(cloth_np, cv2.COLOR_RGB2BGR) if len(cloth_np.shape) == 3 else cloth_np
            cloth_hsv = cv2.cvtColor(cloth_np_rgb, cv2.COLOR_BGR2HSV)
            
            # Create mask for cloth (remove white background)
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([255, 30, 255])
            background_mask = cv2.inRange(cloth_hsv, lower_white, upper_white)
            cloth_mask = 255 - background_mask
            
            # Morphological operations to clean up mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_CLOSE, kernel)
            cloth_mask = cv2.morphologyEx(cloth_mask, cv2.MORPH_OPEN, kernel)
            
            # Apply Gaussian blur for smooth edges
            cloth_mask = cv2.GaussianBlur(cloth_mask, (7, 7), 0)
            cloth_mask = cloth_mask.astype(np.float32) / 255.0
            
            # Step 2: Resize cloth to fit person's upper body
            person_h_ratio = 0.5  # Cloth should cover about 50% of height
            cloth_h_target = int(h * person_h_ratio)
            cloth_w_target = int(cloth_h_target * cloth_np.shape[1] / cloth_np.shape[0])
            
            # Ensure cloth doesn't exceed person width
            if cloth_w_target > w * 0.9:
                cloth_w_target = int(w * 0.9)
                cloth_h_target = int(cloth_w_target * cloth_np.shape[0] / cloth_np.shape[1])
            
            cloth_resized = cv2.resize(cloth_np, (cloth_w_target, cloth_h_target), interpolation=cv2.INTER_CUBIC)
            cloth_mask_resized = cv2.resize(cloth_mask, (cloth_w_target, cloth_h_target), interpolation=cv2.INTER_LINEAR)
            
            # Step 3: Position cloth on person (upper body)
            y_start = int(h * 0.12)  # Start from neck/shoulder area
            x_start = int((w - cloth_w_target) / 2)  # Center horizontally
            y_end = min(y_start + cloth_h_target, h)
            x_end = min(x_start + cloth_w_target, w)
            
            # Adjust if cloth exceeds boundaries
            y_adjust = max(0, y_end - h)
            x_adjust_left = max(0, -x_start)
            x_adjust_right = max(0, x_end - w)
            
            if y_adjust > 0:
                cloth_resized = cloth_resized[y_adjust:, :]
                cloth_mask_resized = cloth_mask_resized[y_adjust:, :]
                y_start -= y_adjust
                y_end = h
            
            if x_adjust_left > 0:
                cloth_resized = cloth_resized[:, x_adjust_left:]
                cloth_mask_resized = cloth_mask_resized[:, x_adjust_left:]
                x_start = 0
                x_end = x_start + cloth_resized.shape[1]
            
            if x_adjust_right > 0:
                cloth_resized = cloth_resized[:, :-x_adjust_right]
                cloth_mask_resized = cloth_mask_resized[:, :-x_adjust_right]
                x_end = w
            
            # Step 4: Blend cloth onto person
            result = person_np.copy().astype(np.float32)
            
            if y_end > y_start and x_end > x_start:
                # Get regions
                cloth_h_actual = y_end - y_start
                cloth_w_actual = x_end - x_start
                
                cloth_region = cloth_resized[:cloth_h_actual, :cloth_w_actual].astype(np.float32)
                person_region = result[y_start:y_end, x_start:x_end].astype(np.float32)
                mask_region = cloth_mask_resized[:cloth_h_actual, :cloth_w_actual]
                
                # Stack mask to 3 channels
                mask_3ch = np.stack([mask_region] * 3, axis=2)
                
                # Feather edges for smoother blending
                feather_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                mask_feathered = cv2.filter2D(mask_3ch, -1, feather_kernel / 25)
                
                # Blend using weighted combination
                blended = cloth_region * mask_feathered + person_region * (1 - mask_feathered)
                result[y_start:y_end, x_start:x_end] = blended
            
            # Step 5: Apply color correction
            # Adjust brightness/saturation for seamless blending
            result_uint8 = np.clip(result, 0, 255).astype(np.uint8)
            result_hsv = cv2.cvtColor(result_uint8, cv2.COLOR_RGB2HSV)
            
            # Slightly adjust saturation in blended area
            if y_end > y_start and x_end > x_start:
                result_hsv[y_start:y_end, x_start:x_end, 1] = cv2.multiply(
                    result_hsv[y_start:y_end, x_start:x_end, 1], 1.05
                )
            
            result_uint8 = cv2.cvtColor(result_hsv, cv2.COLOR_HSV2RGB)
            
            # Step 6: Apply bilateral filter for smooth blending
            result_uint8 = cv2.bilateralFilter(result_uint8, 9, 75, 75)
            
            return result_uint8
            
        except Exception as e:
            logger.error(f"Error in advanced blending: {e}")
            return self.fallback_tryon(person_image, cloth_image)
    
    def fallback_tryon(self, person_image, cloth_image):
        """Basic fallback method for virtual try-on"""
        try:
            logger.info("Using basic fallback try-on method")
            
            # Ensure numpy arrays
            if isinstance(person_image, Image.Image):
                person_np = np.array(person_image)
            else:
                person_np = person_image
                
            if isinstance(cloth_image, Image.Image):
                cloth_np = np.array(cloth_image)
            else:
                cloth_np = cloth_image
            
            # Resize to match
            h, w = person_np.shape[:2]
            cloth_resized = cv2.resize(cloth_np, (w//2, h//3))
            
            # Create result by overlaying cloth
            result = person_np.copy()
            y_start = h//4
            x_start = w//4
            y_end = min(y_start + cloth_resized.shape[0], h)
            x_end = min(x_start + cloth_resized.shape[1], w)
            
            # Enhanced blending
            alpha = 0.8
            if y_end > y_start and x_end > x_start:
                # Get cloth mask for better blending
                cloth_gray = cv2.cvtColor(cloth_resized[:y_end-y_start, :x_end-x_start], cv2.COLOR_RGB2GRAY)
                _, cloth_mask = cv2.threshold(cloth_gray, 240, 1, cv2.THRESH_BINARY_INV)
                cloth_mask = cloth_mask.astype(np.float32)
                cloth_mask = np.stack([cloth_mask] * 3, axis=2)
                
                # Apply mask-based blending
                cloth_region = cloth_resized[:y_end-y_start, :x_end-x_start]
                person_region = result[y_start:y_end, x_start:x_end]
                
                blended = (alpha * cloth_region * cloth_mask + 
                          (1 - alpha * cloth_mask) * person_region)
                
                result[y_start:y_end, x_start:x_end] = blended.astype(np.uint8)
            
            return result
            
        except Exception as e:
            logger.error(f"Error in fallback method: {e}")
            return person_image if isinstance(person_image, np.ndarray) else np.array(person_image)