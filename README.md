# AI_based_waste_classification
Developed an AI-based waste classification system using CNN to categorize images into different waste types. Applied image preprocessing and data augmentation to improve model performance, enabling efficient waste management and supporting environmental sustainability through automated sorting.
# AI-Based Waste Classification using CNN (MobileNetV2)

## Description
Developed an AI-based waste classification system using a CNN with MobileNetV2 to automatically categorize waste images into multiple classes. Applied transfer learning, preprocessing, and data augmentation to improve performance and support efficient waste management.

## Motivation
Proper waste segregation is essential for environmental sustainability. This project aims to automate waste classification, reducing manual effort and improving recycling efficiency.

## Tech Stack
Python, TensorFlow, Keras, MobileNetV2, NumPy, Pandas, Matplotlib

## Features
- Transfer learning using MobileNetV2  
- Frozen base model for efficient training  
- GlobalAveragePooling and Dense layers for classification  
- Dropout for regularization  
- Multi-class waste classification  

## Model Architecture
```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(64, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
