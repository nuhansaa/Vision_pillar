from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
import base64

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables
model = None
class_names = ['American Football', 'Basketball', 'Soccer', 'Tennis', 'Volleyball']
IMG_SIZE = 224

def load_model():
    """Load the trained model"""
    global model
    try:
        model = tf.keras.models.load_model('vision_pillar_model.h5')
        print("✓ Model loaded successfully!")
        return True
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return False

def predict_image(image_path):
    """Make prediction on uploaded image"""
    if model is None:
        return None, None, None
    
    # Load and preprocess image
    img = cv2.imread(image_path)
    if img is None:
        return None, None, None
    
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_preprocessed = preprocess_input(img_resized)
    img_batch = np.expand_dims(img_preprocessed, axis=0)
    
    # Predict
    predictions = model.predict(img_batch, verbose=0)
    predicted_idx = np.argmax(predictions[0])
    predicted_class = class_names[predicted_idx]
    confidence = float(predictions[0][predicted_idx]) * 100
    
    # All predictions
    all_preds = {class_names[i]: float(predictions[0][i]) * 100 
                for i in range(len(class_names))}
    
    return predicted_class, confidence, all_preds

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'})
    
    if file and file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
        try:
            # Save file
            filename = f"temp_{file.filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Predict
            predicted_class, confidence, all_preds = predict_image(filepath)
            
            if predicted_class is None:
                return jsonify({'error': 'Could not process image'})
            
            # Convert to base64
            with open(filepath, 'rb') as img_file:
                img_base64 = base64.b64encode(img_file.read()).decode('utf-8')
            
            # Clean up
            os.remove(filepath)
            
            return jsonify({
                'success': True,
                'predicted_class': predicted_class,
                'confidence': round(confidence, 1),
                'all_predictions': {k: round(v, 1) for k, v in all_preds.items()},
                'image_data': img_base64
            })
            
        except Exception as e:
            return jsonify({'error': f'Error: {str(e)}'})
    
    return jsonify({'error': 'Invalid file format'})

if __name__ == '__main__':
    print("🏀 Starting Sports Classifier...")
    load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)