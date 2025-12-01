import numpy as np
from PIL import Image
import logging
import os
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_test_images():
    """Create simple test images for testing"""
    # Create a simple person image (rectangle with some colors)
    person_img = np.zeros((400, 300, 3), dtype=np.uint8)
    person_img[50:350, 100:200] = [220, 180, 140]  # Body (skin color)
    person_img[50:120, 120:180] = [255, 220, 200]  # Face
    person_img[120:250, 110:190] = [100, 150, 200]  # Shirt area
    
    # Create a simple cloth image (colored rectangle)
    cloth_img = np.ones((300, 250, 3), dtype=np.uint8) * 255  # White background
    cloth_img[50:200, 50:200] = [255, 100, 100]  # Red shirt
    
    return person_img, cloth_img

def test_viton_model():
    """Test the VITON model with sample images"""
    try:
        from viton_model import VITONModel
        
        logger.info("🧪 Testing VITON model...")
        
        # Initialize model
        model = VITONModel()
        
        # Create test images
        person_img, cloth_img = create_test_images()
        
        # Save test images
        os.makedirs('test_images', exist_ok=True)
        Image.fromarray(person_img).save('test_images/test_person.jpg')
        Image.fromarray(cloth_img).save('test_images/test_cloth.jpg')
        
        logger.info("📸 Created test images")
        
        # Test virtual try-on
        result = model.virtual_tryon(person_img, cloth_img)
        
        if result is not None:
            # Save result
            Image.fromarray(result).save('test_images/test_result.jpg')
            logger.info("✅ VITON model test passed!")
            logger.info("🖼️  Test images saved in test_images/ directory")
            return True
        else:
            logger.error("❌ VITON model test failed - no result returned")
            return False
            
    except Exception as e:
        logger.error(f"❌ VITON model test failed: {e}")
        return False

def test_utils():
    """Test utility functions"""
    try:
        logger.info("🔧 Testing utility functions...")
        
        # Test pose estimation
        from utils.pose_estimation import get_pose_keypoints, keypoints_to_heatmap
        
        test_img = np.random.randint(0, 255, (400, 300, 3), dtype=np.uint8)
        keypoints = get_pose_keypoints(test_img)
        heatmap = keypoints_to_heatmap(keypoints, test_img.shape[:2])
        
        logger.info(f"✅ Pose estimation: {keypoints.shape} keypoints")
        
        # Test human parsing
        from utils.human_parsing import get_human_parsing, create_agnostic_person
        
        parsing = get_human_parsing(test_img)
        agnostic = create_agnostic_person(test_img, parsing)
        
        logger.info(f"✅ Human parsing: {parsing.shape} segmentation")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Utils test failed: {e}")
        return False

def main():
    """Main test function"""
    print("🧪 VITON Testing Suite")
    print("="*40)
    
    # Test utilities
    utils_ok = test_utils()
    
    # Test VITON model
    model_ok = test_viton_model()
    
    print("\n" + "="*40)
    if utils_ok and model_ok:
        print("✅ All tests passed!")
        print("🚀 Your VITON system is ready to use!")
    else:
        print("❌ Some tests failed")
        print("Check the error messages above")
    
    return utils_ok and model_ok

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)