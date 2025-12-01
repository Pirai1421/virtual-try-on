from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import base64
import numpy as np
from PIL import Image
import logging
from werkzeug.utils import secure_filename
from virtual_tryon_ai import VirtualTryOnAI
from llm_integration import VirtualTryOnLLM
from io import BytesIO

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
CHECKPOINT_FOLDER = 'checkpoints'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create directories
for folder in [UPLOAD_FOLDER, RESULT_FOLDER, CHECKPOINT_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# Initialize Virtual Try-On AI
try:
    viton_model = VirtualTryOnAI()
    logger.info("Virtual Try-On AI initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize Virtual Try-On AI: {e}")
    viton_model = None

# Initialize LLM Integration
try:
    llm_engine = VirtualTryOnLLM()
    logger.info("LLM integration initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize LLM: {e}")
    llm_engine = None

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_image(image_path):
    """Load and validate image"""
    try:
        img = Image.open(image_path).convert('RGB')
        return np.array(img)
    except Exception as e:
        logger.error(f"Error loading image {image_path}: {e}")
        return None
def image_to_base64(image_array):
    """Convert numpy array to base64 string"""
    try:
        if isinstance(image_array, np.ndarray):
            img = Image.fromarray(image_array.astype('uint8'))
        else:
            img = image_array
        
        buffer = BytesIO()
        img.save(buffer, format='JPEG', quality=95)
        img_str = base64.b64encode(buffer.getvalue()).decode()
        return img_str
    except Exception as e:
        logger.error(f"Error converting image to base64: {e}")
        return None

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'viton_model_loaded': viton_model is not None,
        'device': 'AI-powered',
        'message': 'Virtual Try-On AI is running',
        'features': [
            'Advanced cloth segmentation',
            'Upper body detection',
            'Intelligent cloth warping',
            'Feathered blending with color correction',
            'Bilateral filtering for smooth results'
        ]
    })

@app.route('/api/virtual-tryon', methods=['POST'])
def virtual_tryon_endpoint():
    """Virtual Try-On AI endpoint"""
    try:
        # Validate request
        if 'person_image' not in request.files or 'cloth_image' not in request.files:
            return jsonify({
                'status': 'error',
                'message': 'Missing person_image or cloth_image files'
            }), 400

        person_file = request.files['person_image']
        cloth_file = request.files['cloth_image']

        # Validate files
        if person_file.filename == '' or cloth_file.filename == '':
            return jsonify({
                'status': 'error',
                'message': 'No file selected'
            }), 400

        if not (allowed_file(person_file.filename) and allowed_file(cloth_file.filename)):
            return jsonify({
                'status': 'error',
                'message': 'Invalid file type. Supported: PNG, JPG, JPEG, GIF'
            }), 400

        # Save uploaded files temporarily
        person_filename = secure_filename(f"person_{person_file.filename}")
        cloth_filename = secure_filename(f"cloth_{cloth_file.filename}")
        
        person_path = os.path.join(UPLOAD_FOLDER, person_filename)
        cloth_path = os.path.join(UPLOAD_FOLDER, cloth_filename)
        
        person_file.save(person_path)
        cloth_file.save(cloth_path)

        # Load images
        person_image = load_image(person_path)
        cloth_image = load_image(cloth_path)

        if person_image is None or cloth_image is None:
            return jsonify({
                'status': 'error',
                'message': 'Error processing uploaded images'
            }), 500

        # Log image dimensions
        logger.info(f"Person image shape: {person_image.shape}")
        logger.info(f"Cloth image shape: {cloth_image.shape}")

        # Perform virtual try-on
        logger.info("Starting AI-based virtual try-on process")
        
        if viton_model is not None:
            result_image = viton_model.virtual_tryon(person_image, cloth_image)
        else:
            return jsonify({
                'status': 'error',
                'message': 'VITON model not available'
            }), 500

        if result_image is None:
            return jsonify({
                'status': 'error',
                'message': 'Virtual try-on process failed'
            }), 500

        # Convert result to base64
        result_base64 = image_to_base64(result_image)
        
        if result_base64 is None:
            return jsonify({
                'status': 'error',
                'message': 'Error encoding result image'
            }), 500

        # Clean up temporary files
        try:
            os.remove(person_path)
            os.remove(cloth_path)
        except:
            pass

        logger.info("AI-based virtual try-on completed successfully")
        
        # Get LLM analysis if available
        llm_analysis = None
        if llm_engine:
            try:
                llm_analysis = llm_engine.analyze_clothing_fit(
                    person_description="Person from uploaded image",
                    cloth_description="Clothing from uploaded image",
                    fit_metrics={
                        'cloth_width_ratio': 0.8,
                        'coverage_ratio': 0.45,
                        'fit_quality': 'good'
                    }
                )
                logger.info("LLM analysis completed")
            except Exception as e:
                logger.warning(f"LLM analysis failed: {e}")
        
        response_data = {
            'status': 'success',
            'result_image': result_base64,
            'message': 'Virtual try-on completed using AI',
            'processing_info': {
                'model': 'Virtual Try-On AI',
                'features': [
                    'Advanced cloth segmentation',
                    'Upper body detection',
                    'Intelligent warping',
                    'Feathered blending'
                ]
            }
        }
        
        # Add LLM analysis if available
        if llm_analysis:
            response_data['llm_analysis'] = llm_analysis
        
        return jsonify(response_data)

    except Exception as e:
        logger.error(f"VITON virtual try-on error: {e}")
        return jsonify({
            'status': 'error',
            'message': f'Internal server error: {str(e)}'
        }), 500

@app.route('/api/styling-tips', methods=['POST'])
def get_styling_tips():
    """Get AI-powered styling tips based on clothing and body type"""
    try:
        data = request.get_json()
        
        if not data or 'cloth_type' not in data or 'body_type' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Missing cloth_type or body_type'
            }), 400
        
        cloth_type = data.get('cloth_type', '')
        body_type = data.get('body_type', '')
        occasion = data.get('occasion', 'casual')
        
        if llm_engine:
            tips = llm_engine.generate_styling_tips(cloth_type, body_type, occasion)
            return jsonify({
                'status': 'success',
                'tips': tips
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'LLM engine not available'
            }), 500
            
    except Exception as e:
        logger.error(f"Error generating styling tips: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/fabric-care', methods=['POST'])
def get_fabric_care():
    """Get fabric care recommendations using LLM"""
    try:
        data = request.get_json()
        
        if not data or 'fabric_type' not in data:
            return jsonify({
                'status': 'error',
                'message': 'Missing fabric_type'
            }), 400
        
        fabric_type = data.get('fabric_type', '')
        
        if llm_engine:
            care_tips = llm_engine.get_fabric_care_tips(fabric_type)
            return jsonify({
                'status': 'success',
                'care': care_tips
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'LLM engine not available'
            }), 500
            
    except Exception as e:
        logger.error(f"Error getting fabric care: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/clothing-analysis', methods=['POST'])
def analyze_clothing_fit():
    """Analyze clothing fit using LLM"""
    try:
        data = request.get_json()
        
        required_fields = ['person_description', 'cloth_description']
        if not data or not all(field in data for field in required_fields):
            return jsonify({
                'status': 'error',
                'message': f'Missing required fields: {required_fields}'
            }), 400
        
        person_desc = data.get('person_description', '')
        cloth_desc = data.get('cloth_description', '')
        fit_metrics = data.get('fit_metrics', {})
        
        if llm_engine:
            analysis = llm_engine.analyze_clothing_fit(person_desc, cloth_desc, fit_metrics)
            return jsonify({
                'status': 'success',
                'analysis': analysis
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'LLM engine not available'
            }), 500
            
    except Exception as e:
        logger.error(f"Error analyzing clothing: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded models"""
    info = {
        'status': 'success',
        'virtual_try_on_ai': {
            'model_type': 'Virtual Try-On AI',
            'status': 'loaded' if viton_model is not None else 'not_loaded',
            'features': [
                'Advanced cloth segmentation using HSV color detection',
                'Upper body region detection',
                'Intelligent cloth warping and resizing',
                'Feathered edge blending',
                'Color correction for seamless integration',
                'Bilateral filtering for smooth results'
            ],
            'processing_pipeline': [
                'Step 1: Segment cloth from white background',
                'Step 2: Detect person\'s upper body region',
                'Step 3: Warp cloth to fit upper body dimensions',
                'Step 4: Blend cloth with advanced masking',
                'Step 5: Apply color correction',
                'Step 6: Smooth with bilateral filter'
            ]
        },
        'llm_engine': {
            'status': 'loaded' if llm_engine is not None else 'not_loaded',
            'capabilities': [
                'Clothing fit analysis and scoring',
                'Style recommendations based on body type and occasion',
                'Fabric care and maintenance tips',
                'Color compatibility analysis',
                'Personalized styling suggestions'
            ],
            'features': [
                'AI-powered fit assessment (0-100 score)',
                'Color match recommendations',
                'Styling tips for different body types',
                'Accessory and footwear suggestions',
                'Fabric care instructions',
                'Occasion-specific styling advice'
            ]
        }
    }
    
    return jsonify(info)

@app.route('/api/test-processing', methods=['POST'])
def test_processing():
    """Test endpoint for debugging image processing"""
    try:
        if 'test_image' not in request.files:
            return jsonify({'error': 'No test image provided'}), 400
        
        test_file = request.files['test_image']
        test_path = os.path.join(UPLOAD_FOLDER, f"test_{test_file.filename}")
        test_file.save(test_path)
        
        # Load and process test image
        test_image = load_image(test_path)
        
        if test_image is None:
            return jsonify({'error': 'Failed to load test image'}), 500
        
        # Test pose estimation
        from utils.pose_estimation import get_pose_keypoints, keypoints_to_heatmap
        keypoints = get_pose_keypoints(test_image)
        pose_heatmap = keypoints_to_heatmap(keypoints, test_image.shape[:2])
        
        # Test human parsing
        from utils.human_parsing import get_human_parsing
        parsing = get_human_parsing(test_image)
        
        # Clean up
        os.remove(test_path)
        
        return jsonify({
            'status': 'success',
            'image_shape': test_image.shape,
            'keypoints_detected': len(keypoints),
            'parsing_labels': int(parsing.max()),
            'pose_heatmap_shape': pose_heatmap.shape
        })
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({
        'status': 'error',
        'message': 'File too large. Maximum size is 16MB.'
    }), 413

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        'status': 'error',
        'message': 'Internal server error'
    }), 500

if __name__ == '__main__':
    print("="*60)
    print("🚀 Virtual Try-On AI Server")
    print("="*60)
    print(f"📊 AI Model loaded: {viton_model is not None}")
    print(f"🌐 Server: http://localhost:5000")
    print("="*60)
    print("🎯 Endpoints:")
    print("   GET  /api/health - Health check")
    print("   POST /api/virtual-tryon - Main try-on endpoint")
    print("   GET  /api/model-info - Model information")
    print("   POST /api/test-processing - Debug processing")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)