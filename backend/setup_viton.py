import os
import torch
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if all required dependencies are installed"""
    required_packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'),
        ('PIL', 'Pillow'),
        ('flask', 'Flask'),
        ('sklearn', 'scikit-learn')
    ]
    
    missing_packages = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            logger.info(f"✅ {name} - OK")
        except ImportError:
            logger.error(f"❌ {name} - MISSING")
            missing_packages.append(name)
    
    return missing_packages

def setup_directories():
    """Create necessary directories"""
    directories = [
        'networks',
        'utils', 
        'checkpoints',
        'uploads',
        'results',
        'test_images'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"📁 Created directory: {directory}")

def check_gpu_availability():
    """Check GPU availability"""
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"🎮 GPU Available: {gpu_name} (Count: {gpu_count})")
        return True
    else:
        logger.info("💻 Using CPU (No GPU available)")
        return False

def create_sample_checkpoint():
    """Create a sample checkpoint file"""
    checkpoint_path = 'checkpoints/viton_model.pth'
    
    if not os.path.exists(checkpoint_path):
        logger.info("📦 Creating sample checkpoint...")
        
        # Create dummy checkpoint structure
        sample_checkpoint = {
            'model_info': 'VITON Sample Checkpoint',
            'version': '1.0',
            'note': 'Replace with actual pretrained weights for better results'
        }
        
        torch.save(sample_checkpoint, checkpoint_path)
        logger.info(f"✅ Sample checkpoint created at {checkpoint_path}")
    else:
        logger.info(f"✅ Checkpoint already exists at {checkpoint_path}")

def test_model_import():
    """Test if the VITON model can be imported"""
    try:
        from viton_model import VITONModel
        logger.info("✅ VITON model import - OK")
        
        # Try to initialize (without loading weights)
        model = VITONModel()
        logger.info("✅ VITON model initialization - OK")
        return True
    except Exception as e:
        logger.error(f"❌ VITON model import/init failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 VITON Virtual Try-On Setup")
    print("="*50)
    
    # Check dependencies
    print("\n📋 Checking Dependencies...")
    missing = check_dependencies()
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("Install them with: pip install -r requirements.txt")
        return False
    
    # Setup directories
    print("\n📁 Setting up directories...")
    setup_directories()
    
    # Check GPU
    print("\n🔍 Checking GPU availability...")
    gpu_available = check_gpu_availability()
    
    # Create sample checkpoint
    print("\n📦 Setting up model checkpoint...")
    create_sample_checkpoint()
    
    # Test model import
    print("\n🧪 Testing model import...")
    model_ok = test_model_import()
    
    print("\n" + "="*50)
    if model_ok:
        print("✅ Setup completed successfully!")
        print("\n🚀 Next steps:")
        print("1. Start the server: python app.py")
        print("2. Open frontend and test with sample images")
        print("3. (Optional) Replace sample checkpoint with pretrained weights")
    else:
        print("❌ Setup completed with issues")
        print("Check the error messages above and fix them before proceeding")
    
    return model_ok

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)