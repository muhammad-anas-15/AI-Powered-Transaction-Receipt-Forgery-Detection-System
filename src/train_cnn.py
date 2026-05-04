import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def train_cnn():
    # 1. Setup Data Generators (Preprocessing)
    train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
    
    # Update directory path if needed
    data_dir = 'dataset/' 
    
    train_generator = train_datagen.flow_from_directory(
        data_dir, target_size=(224, 224), batch_size=32, class_mode='binary', subset='training')

    # 2. Build Model using MobileNetV2 (Topic: Transfer Learning)
    base_model = tf.keras.applications.MobileNetV2(input_shape=(224,224,3), include_top=False, weights='imagenet')
    base_model.trainable = False # Freeze the base layers

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(1, activation='sigmoid') # Output 0 (Real) to 1 (Fake)
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    # 3. Train (Even 5 epochs is enough for a project demo)
    print("Starting CNN Training...")
    model.fit(train_generator, epochs=5)
    
    # 4. Save
    model.save('models/cnn_model.h5')
    print("Model saved to models/cnn_model.h5")

if __name__ == "__main__":
    train_cnn()