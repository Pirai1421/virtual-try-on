import logging
import os
from typing import Optional, Dict, Any
import json

logger = logging.getLogger(__name__)

class VirtualTryOnLLM:
    """LLM Integration for Virtual Try-On Analysis and Recommendations"""
    
    def __init__(self):
        """Initialize LLM with available API keys"""
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        self.using_openai = self.openai_api_key is not None
        
        if self.using_openai:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.openai_api_key)
                logger.info("OpenAI client initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI: {e}")
                self.using_openai = False
        else:
            logger.info("No OpenAI API key found - using local LLM fallback")
            self.using_openai = False
    
    def analyze_clothing_fit(self, person_description: str, cloth_description: str, 
                            fit_metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze clothing fit using LLM
        
        Args:
            person_description: Description of person (e.g., "slim, tall male")
            cloth_description: Description of cloth (e.g., "yellow dress, knee length")
            fit_metrics: Metrics from image analysis (body dimensions, cloth dimensions)
        
        Returns:
            Dictionary with analysis and recommendations
        """
        try:
            if self.using_openai:
                return self._analyze_with_openai(person_description, cloth_description, fit_metrics)
            else:
                return self._analyze_with_local(person_description, cloth_description, fit_metrics)
        except Exception as e:
            logger.error(f"Error in clothing fit analysis: {e}")
            return self._get_fallback_analysis()
    
    def _analyze_with_openai(self, person_desc: str, cloth_desc: str, 
                            metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze using OpenAI API"""
        try:
            prompt = f"""
Analyze the virtual try-on fit based on the following information:

Person Description: {person_desc}
Clothing Description: {cloth_desc}
Fit Metrics: {json.dumps(metrics)}

Provide analysis in this exact JSON format:
{{
    "fit_score": <0-100>,
    "fit_assessment": "<detailed assessment>",
    "color_match": "<color compatibility>",
    "style_recommendation": "<style advice>",
    "adjustments": ["<suggestion1>", "<suggestion2>"],
    "confidence": <0-100>
}}
"""
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=300
            )
            
            result_text = response.choices[0].message.content
            
            # Parse JSON from response
            import json
            result = json.loads(result_text)
            return result
            
        except Exception as e:
            logger.error(f"OpenAI analysis failed: {e}")
            return self._get_fallback_analysis()
    
    def _analyze_with_local(self, person_desc: str, cloth_desc: str, 
                           metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Local fallback analysis using heuristics"""
        try:
            # Extract key information
            person_lower = person_desc.lower()
            cloth_lower = cloth_desc.lower()
            
            # Calculate fit score based on heuristics
            fit_score = 75
            
            # Adjust based on fit metrics
            if metrics.get('cloth_width_ratio', 0) > 1.2:
                fit_score -= 15
            elif metrics.get('cloth_width_ratio', 0) < 0.6:
                fit_score -= 10
            
            if metrics.get('coverage_ratio', 0) < 0.3:
                fit_score -= 10
            
            # Color compatibility
            color_match = "Good"
            if 'yellow' in cloth_lower and 'dark' in person_lower:
                color_match = "Excellent - Yellow complements darker skin tones"
            elif 'black' in cloth_lower:
                color_match = "Versatile - Black works with any style"
            else:
                color_match = "Good - Standard color compatibility"
            
            # Style recommendation
            style_rec = "The outfit presents a nice casual look"
            if 'dress' in cloth_lower:
                style_rec = "Elegant dress choice - Perfect for both casual and semi-formal occasions"
            elif 'shirt' in cloth_lower:
                style_rec = "Classic shirt - Versatile for multiple styling options"
            
            return {
                "fit_score": fit_score,
                "fit_assessment": "The clothing fits well with good proportions",
                "color_match": color_match,
                "style_recommendation": style_rec,
                "adjustments": [
                    "Consider adding accessories to complete the look",
                    "The length appears appropriate for your frame"
                ],
                "confidence": 85
            }
        except Exception as e:
            logger.error(f"Local analysis failed: {e}")
            return self._get_fallback_analysis()
    
    def _get_fallback_analysis(self) -> Dict[str, Any]:
        """Return default analysis when all else fails"""
        return {
            "fit_score": 80,
            "fit_assessment": "The clothing appears to fit well overall",
            "color_match": "Color compatibility looks good",
            "style_recommendation": "The style suits the occasion",
            "adjustments": ["The fit and drape look natural"],
            "confidence": 70
        }
    
    def generate_styling_tips(self, cloth_type: str, body_type: str, 
                             occasion: str = "casual") -> Dict[str, Any]:
        """
        Generate styling tips using LLM
        
        Args:
            cloth_type: Type of clothing (e.g., "dress", "shirt", "pants")
            body_type: Body type (e.g., "slim", "athletic", "curvy")
            occasion: Occasion (e.g., "casual", "formal", "party")
        
        Returns:
            Styling tips and recommendations
        """
        try:
            if self.using_openai:
                return self._get_tips_openai(cloth_type, body_type, occasion)
            else:
                return self._get_tips_local(cloth_type, body_type, occasion)
        except Exception as e:
            logger.error(f"Error generating styling tips: {e}")
            return self._get_default_tips()
    
    def _get_tips_openai(self, cloth_type: str, body_type: str, 
                        occasion: str) -> Dict[str, Any]:
        """Get tips from OpenAI"""
        try:
            prompt = f"""
Generate styling tips for wearing a {cloth_type} for someone with a {body_type} body type for a {occasion} occasion.

Provide response in this JSON format:
{{
    "styling_tips": ["<tip1>", "<tip2>", "<tip3>"],
    "accessory_suggestions": ["<accessory1>", "<accessory2>"],
    "footwear_recommendations": "<recommendation>",
    "overall_advice": "<general styling advice>"
}}
"""
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=250
            )
            
            result_text = response.choices[0].message.content
            result = json.loads(result_text)
            return result
            
        except Exception as e:
            logger.error(f"OpenAI tips generation failed: {e}")
            return self._get_default_tips()
    
    def _get_tips_local(self, cloth_type: str, body_type: str, 
                       occasion: str) -> Dict[str, Any]:
        """Local fallback for styling tips"""
        try:
            tips = []
            accessories = []
            footwear = "Neutral shoes that complement the outfit"
            
            # Generate tips based on clothing type
            if 'dress' in cloth_type.lower():
                tips = [
                    "Add a belt to define your waist and create shape",
                    "Pair with a light jacket for a polished look",
                    "Consider the length and adjust with heels or flats accordingly"
                ]
                accessories = ["Statement necklace", "Clutch bag", "Hair clip"]
                if 'casual' in occasion.lower():
                    footwear = "Comfortable flats or sneakers for casual elegance"
                else:
                    footwear = "Elegant heels to elevate the dress"
                    
            elif 'shirt' in cloth_type.lower():
                tips = [
                    "Tuck in partially for a trendy, relaxed look",
                    "Layer with a sweater or blazer",
                    "Roll up sleeves for a casual aesthetic"
                ]
                accessories = ["Wristwatch", "Sunglasses", "Minimal jewelry"]
                footwear = "Jeans with sneakers or professional shoes"
                
            elif 'pants' in cloth_type.lower():
                tips = [
                    "Ensure proper length that just touches the shoe",
                    "Pair with a fitted top for balance",
                    "Consider the rise - high-rise for vintage appeal"
                ]
                accessories = ["Belt", "Bracelet", "Watch"]
                footwear = "Clean sneakers or loafers"
            
            # Adjust based on body type
            if 'slim' in body_type.lower():
                tips.append("Choose fitted styles to flatter your frame")
            elif 'curvy' in body_type.lower():
                tips.append("Wrap dresses and fitted styles accentuate curves beautifully")
            elif 'athletic' in body_type.lower():
                tips.append("Layering can add dimension to athletic builds")
            
            return {
                "styling_tips": tips,
                "accessory_suggestions": accessories,
                "footwear_recommendations": footwear,
                "overall_advice": f"This {cloth_type} works great for {occasion} occasions. Have confidence in your style!"
            }
            
        except Exception as e:
            logger.error(f"Local tips generation failed: {e}")
            return self._get_default_tips()
    
    def _get_default_tips(self) -> Dict[str, Any]:
        """Return default styling tips"""
        return {
            "styling_tips": [
                "Ensure the fit is comfortable and flattering",
                "Choose colors that complement your skin tone",
                "Balance proportions with appropriate accessories"
            ],
            "accessory_suggestions": ["Watch", "Jewelry", "Bag"],
            "footwear_recommendations": "Choose comfortable, matching footwear",
            "overall_advice": "Express your unique style with confidence!"
        }
    
    def get_fabric_care_tips(self, fabric_type: str) -> Dict[str, Any]:
        """Get fabric care recommendations"""
        try:
            care_guide = {
                "cotton": {
                    "washing": "Wash in cool water with gentle detergent",
                    "drying": "Hang dry or tumble dry on low",
                    "ironing": "Iron on medium heat",
                    "storage": "Fold and store in cool, dry place"
                },
                "polyester": {
                    "washing": "Wash in warm water with mild detergent",
                    "drying": "Tumble dry on low or hang dry",
                    "ironing": "Iron on low heat if needed",
                    "storage": "Hang in closet or fold carefully"
                },
                "silk": {
                    "washing": "Hand wash with silk-specific detergent",
                    "drying": "Hang dry away from direct sunlight",
                    "ironing": "Iron on low heat with protection cloth",
                    "storage": "Hang on padded hangers"
                },
                "wool": {
                    "washing": "Hand wash in cool water",
                    "drying": "Lay flat to dry",
                    "ironing": "Steam press gently",
                    "storage": "Fold and store with mothballs"
                }
            }
            
            fabric_lower = fabric_type.lower()
            for fabric, care in care_guide.items():
                if fabric in fabric_lower:
                    return {"status": "success", "fabric": fabric, **care}
            
            return {"status": "success", "fabric": "general", **care_guide.get("cotton", {})}
            
        except Exception as e:
            logger.error(f"Error getting fabric care tips: {e}")
            return {"status": "error", "message": "Could not retrieve care tips"}
