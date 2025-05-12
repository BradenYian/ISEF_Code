import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from tqdm import tqdm
from cleverhans.tf2.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.tf2.attacks.projected_gradient_descent import projected_gradient_descent
from cleverhans.tf2.attacks.basic_iterative_method import basic_iterative_method
import matplotlib.pyplot as plt
from art.attacks.evasion import FastGradientMethod, CarliniL2Method, ProjectedGradientDescent, DeepFool, BasicIterativeMethod
from cleverhans.tf2.attacks import carlini_wagner_l2
from sklearn.model_selection import train_test_split

attack_labels = ['FGSM', 'PGD', 'Custom C&W', 'Custom DeepFool', 'BIM', 'Clean']

input_shape = (224, 224, 3) #EfficientNetV2B0 model input shape

def create_difference_image_model(num_classes):
    base_model = efficientnet_v2.EfficientNetV2B0(input_shape=(224,224,3), include_top=False, weights='imagenet')
    base_model.trainable = False  # Freeze base model to use pre-trained features

    keras_model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])
    
    return keras_model

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

from tensorflow.keras.preprocessing.image import ImageDataGenerator




batch_size = 256 #maybe you want to try making this higher like sqrt of 37500
target_size = (224,224)

train_gen = ImageDataGenerator(rotation_range=15, width_shift_range=0.2, zoom_range=0.2, horizontal_flip=True)
train_generator = train_gen.flow_from_dataframe(
    data_attack_classifier_train,
    x_col="diff_file",
    y_col="attack",
    target_size=target_size,
    batch_size=batch_size,
)

valid_gen = ImageDataGenerator()
valid_generator = valid_gen.flow_from_dataframe(
    data_attack_classifier_test,
    x_col="diff_file",
    y_col="attack",
    target_size=target_size,
    batch_size=batch_size,
    shuffle=False
)



difference_model = create_difference_image_model(num_classes=len(attack_labels))
plateau = ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=1, verbose=1)
earlystopping = EarlyStopping(monitor="val_loss", patience=3, verbose=1)

difference_model.compile(optimizer=optimizers.SGD(learning_rate=0.01, momentum=0.9),
              loss="categorical_crossentropy",
              metrics=["accuracy"])


history = difference_model.fit(train_generator,
                    epochs=3,
                    validation_data=valid_generator,
                    callbacks=[early_stopping, reduce_lr]
                   )
import os

model_save_path = "saved_models/difference_image_model.keras"

os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

difference_model.save(model_save_path)

print(f"Model saved successfully at {model_save_path}")


