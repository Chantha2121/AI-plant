#!/usr/bin/env python3
"""
ONNX Model Preprocessing and Inference Helper
==============================================

This script provides helper functions for preprocessing images and running inference
with the MobileNetV3 plant disease ONNX model.
"""

import numpy as np
import cv2
import onnxruntime as ort
import json
from PIL import Image
from typing import List, Tuple, Union
import os


class PlantDiseaseONNXPredictor:
    """
    Complete predictor class for plant disease classification using ONNX model.
    Handles preprocessing, inference, and postprocessing.
    """
    
    def __init__(self, onnx_model_path: str, class_names_path: str = None):
        """
        Initialize the predictor.
        
        Args:
            onnx_model_path: Path to the ONNX model file
            class_names_path: Path to the class names JSON file
        """
        self.onnx_model_path = onnx_model_path
        self.session = ort.InferenceSession(onnx_model_path)
        
        # Load class names
        if class_names_path and os.path.exists(class_names_path):
            with open(class_names_path, 'r') as f:
                self.class_names = json.load(f)
        else:
            # Default class names for 38 plant diseases
            self.class_names = self._get_default_class_names()
        
        # Model info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        
        print(f"✅ ONNX model loaded: {onnx_model_path}")
        print(f"📊 Input shape: {self.input_shape}")
        print(f"🏷️  Number of classes: {len(self.class_names)}")
    
    def _get_default_class_names(self) -> List[str]:
        """Get default class names for 38 plant diseases."""
        return [
            "Apple___Apple_scab",
            "Apple___Black_rot", 
            "Apple___Cedar_apple_rust",
            "Apple___healthy",
            "Blueberry___healthy",
            "Cherry_(including_sour)___Powdery_mildew",
            "Cherry_(including_sour)___healthy",
            "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
            "Corn_(maize)___Common_rust_",
            "Corn_(maize)___Northern_Leaf_Blight",
            "Corn_(maize)___healthy",
            "Grape___Black_rot",
            "Grape___Esca_(Black_Measles)",
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
            "Grape___healthy",
            "Orange___Haunglongbing_(Citrus_greening)",
            "Peach___Bacterial_spot",
            "Peach___healthy",
            "Pepper,_bell___Bacterial_spot",
            "Pepper,_bell___healthy",
            "Potato___Early_blight",
            "Potato___Late_blight",
            "Potato___healthy",
            "Raspberry___healthy",
            "Soybean___healthy",
            "Squash___Powdery_mildew",
            "Strawberry___Leaf_scorch",
            "Strawberry___healthy",
            "Tomato___Bacterial_spot",
            "Tomato___Early_blight",
            "Tomato___Late_blight",
            "Tomato___Leaf_Mold",
            "Tomato___Septoria_leaf_spot",
            "Tomato___Spider_mites Two-spotted_spider_mite",
            "Tomato___Target_Spot",
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
            "Tomato___Tomato_mosaic_virus",
            "Tomato___healthy"
        ]
    
    def preprocess_image(self, image_input: Union[str, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Preprocess image for model inference.
        
        Args:
            image_input: Can be:
                - str: Path to image file
                - np.ndarray: Image array (H, W, C) in BGR or RGB format
                - PIL.Image: PIL Image object
        
        Returns:
            Preprocessed image tensor of shape (1, 3, 224, 224) ready for ONNX inference
        """
        
        # Load image based on input type
        if isinstance(image_input, str):
            # Load from file path
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image file not found: {image_input}")
            
            # Use OpenCV to load image
            image = cv2.imread(image_input)
            if image is None:
                # Fallback to PIL
                image = Image.open(image_input)
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                image = np.array(image)
            else:
                # Convert BGR to RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
        elif isinstance(image_input, np.ndarray):
            image = image_input.copy()
            # Assume it's already in RGB format
            
        elif isinstance(image_input, Image.Image):
            if image_input.mode != 'RGB':
                image_input = image_input.convert('RGB')
            image = np.array(image_input)
            
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        # Resize to 224x224
        image = cv2.resize(image, (224, 224))
        
        # Convert to float32 and normalize to [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # Transpose to CHW format and add batch dimension
        image = np.transpose(image, (2, 0, 1))  # HWC -> CHW
        image = np.expand_dims(image, axis=0)   # Add batch dimension -> (1, 3, 224, 224)
        
        return image
    
    def predict(self, image_input: Union[str, np.ndarray, Image.Image], 
                top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Predict plant disease from image.
        
        Args:
            image_input: Image to classify (path, numpy array, or PIL Image)
            top_k: Number of top predictions to return
        
        Returns:
            List of tuples (class_name, confidence_score) sorted by confidence
        """
        
        # Preprocess image
        preprocessed_image = self.preprocess_image(image_input)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: preprocessed_image})
        logits = outputs[0]  # Shape: (1, num_classes)
        
        # Apply softmax to get probabilities
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))  # Numerical stability
        probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        # Get top-k predictions
        top_indices = np.argsort(probabilities[0])[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            class_name = self.class_names[idx]
            confidence = float(probabilities[0][idx])
            results.append((class_name, confidence))
        
        return results
    
    def predict_batch(self, image_batch: List[Union[str, np.ndarray, Image.Image]], 
                     top_k: int = 5) -> List[List[Tuple[str, float]]]:
        """
        Predict plant disease for a batch of images.
        
        Args:
            image_batch: List of images to classify
            top_k: Number of top predictions to return per image
        
        Returns:
            List of prediction results, one per input image
        """
        
        # Preprocess all images
        preprocessed_batch = []
        for image_input in image_batch:
            preprocessed_image = self.preprocess_image(image_input)
            preprocessed_batch.append(preprocessed_image[0])  # Remove batch dimension
        
        # Stack into batch
        batch_tensor = np.stack(preprocessed_batch, axis=0)  # Shape: (batch_size, 3, 224, 224)
        
        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: batch_tensor})
        logits = outputs[0]  # Shape: (batch_size, num_classes)
        
        # Apply softmax to get probabilities
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        # Get top-k predictions for each image
        batch_results = []
        for i in range(len(image_batch)):
            top_indices = np.argsort(probabilities[i])[-top_k:][::-1]
            
            results = []
            for idx in top_indices:
                class_name = self.class_names[idx]
                confidence = float(probabilities[i][idx])
                results.append((class_name, confidence))
            
            batch_results.append(results)
        
        return batch_results


def demo_usage():
    """Demonstrate how to use the ONNX model."""
    
    print("🌱 Plant Disease ONNX Model Demo")
    print("=" * 50)
    
    # Initialize predictor
    try:
        predictor = PlantDiseaseONNXPredictor(
            onnx_model_path="mobilenetv3_large_100_plant_disease.onnx",
            class_names_path="class_names_38.json"
        )
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return
    
    # Test with sample image if available
    sample_image = None
    sample_dirs = [
        "data/plant38_splitted/test",
        "data/plant38_splitted/val", 
        "data/plant38_splitted/train"
    ]
    
    for sample_dir in sample_dirs:
        if os.path.exists(sample_dir):
            class_dirs = [d for d in os.listdir(sample_dir) if os.path.isdir(os.path.join(sample_dir, d))]
            if class_dirs:
                class_path = os.path.join(sample_dir, class_dirs[0])
                images = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                if images:
                    sample_image = os.path.join(class_path, images[0])
                    break
    
    if sample_image:
        print(f"\n🖼️  Testing with sample image: {sample_image}")
        
        try:
            predictions = predictor.predict(sample_image, top_k=5)
            
            print(f"\n📊 Top 5 Predictions:")
            for i, (class_name, confidence) in enumerate(predictions):
                print(f"  {i+1}. {class_name}: {confidence:.4f} ({confidence*100:.2f}%)")
                
        except Exception as e:
            print(f"❌ Prediction failed: {e}")
    
    else:
        print(f"\n⚠️  No sample images found. Testing with random image...")
        
        # Create a random image for testing
        random_image = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
        
        try:
            predictions = predictor.predict(random_image, top_k=3)
            
            print(f"\n📊 Top 3 Predictions (random image):")
            for i, (class_name, confidence) in enumerate(predictions):
                print(f"  {i+1}. {class_name}: {confidence:.4f}")
                
        except Exception as e:
            print(f"❌ Prediction failed: {e}")


if __name__ == "__main__":
    demo_usage()