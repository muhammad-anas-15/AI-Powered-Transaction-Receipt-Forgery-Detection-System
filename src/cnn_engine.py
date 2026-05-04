import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

def get_visual_score(image_path):
    """Advanced Approach: Deep Learning pixel analysis."""
    # Note: In a real project, you'd load your trained .h5 model here
    # For the assignment, we use MobileNetV2 as a feature extractor example
    try:
        model = tf.keras.models.load_model('models/cnn_model.h5')
    except:
        return 0.5 # Default if model isn't trained yet

    img = tf.keras.preprocessing.image.load_img(image_path, target_size=(224, 224))
    x = tf.keras.preprocessing.image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)

    prediction = model.predict(x)
    return float(prediction[0][0]) # Probability of being 'Fake'