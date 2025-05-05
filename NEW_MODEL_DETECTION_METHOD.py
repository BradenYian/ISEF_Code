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
# Load CIFAR-10 dataset

attack_labels = ['FGSM', 'PGD', 'Custom C&W', 'Custom DeepFool', 'BIM', 'Clean']



from sklearn.model_selection import train_test_split

import os
import glob
import pandas as pd
import numpy as np
import cv2
from tensorflow.keras.utils import to_categorical

seed = 2022
np.random.seed(seed)
tf.random.set_seed(seed)
(train_data, train_label), (test_data, test_label) = cifar10.load_data()

#train_label = to_categorical(train_label)
#test_label = to_categorical(test_label)
train_data = train_data.astype("float32")
test_data = test_data.astype("float32")
#EfficientNetV2 models expect their inputs to be float tensors of pixels with values in the [0-255] range.
cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
train_labels_list = [cifar10_classes[x[0]] for x in train_label]
test_labels_list = [cifar10_classes[x[0]] for x in test_label]


import cv2
train_data.shape
import os

# Create the directory if it doesn't exist

import glob
files = sorted([i for i in glob.glob("cifar//*")])
dataframe = pd.DataFrame({"filepath":files, "label":train_labels_list})
#dataframe
data_temp, data_extra = train_test_split(dataframe, test_size=0.04, random_state=seed, shuffle=True, stratify=dataframe['label'])
data_temp, data_adversarial = train_test_split(data_temp, test_size=0.375, random_state=seed, shuffle=True, stratify=data_temp['label'])
data_base, data_attack_classifier = train_test_split(data_temp, test_size=0.4, random_state=seed, shuffle=True, stratify=data_temp['label'])
data_attack_classifier = pd.concat([data_attack_classifier]*6, ignore_index=True)
data_attack_classifier = data_attack_classifier.sort_values(by=['label', 'filepath'])
attack_labels = ['FGSM', 'PGD', 'Custom C&W', 'Custom DeepFool', 'BIM', 'Clean']
data_attack_classifier['attack'] = attack_labels*12000
data_attack_classifier = data_attack_classifier.sample(frac=1, random_state=seed)
data_adversarial = data_adversarial.sort_values(by='label')
data_adversarial['attack'] = attack_labels*3000
data_adversarial = data_adversarial.sample(frac=1, random_state=seed)

print(data_attack_classifier.head())

def generate_attacked_filenames(filename, attack):
  folders = filename.split("\\")
  prefix = folders[1].split(".")
  return "attacked_classifier_attacked\\" + prefix[0] + "_" + attack + "." + prefix[1]

data_attack_classifier['attacked_file'] = data_attack_classifier.apply(lambda x: generate_attacked_filenames(x['filepath'], x['attack']), axis=1)
def generate_clean_filenames(filename):
  folders = filename.split("\\")
  prefix = folders[1].split(".")
  return "attacked_classifier_attacked\\" + prefix[0] + "_Clean.png"
data_attack_classifier['clean_file'] = data_attack_classifier['filepath'].apply(generate_clean_filenames)

###Added Code
def generate_attacked_filenames(filename, attack):
  folders = filename.split("\\")
  prefix = folders[1].split(".")
  return "data_adversarial_attacked\\" + prefix[0] + "_" + attack + "." + prefix[1]

data_adversarial['attacked_file'] = data_adversarial.apply(lambda x: generate_attacked_filenames(x['filepath'], x['attack']), axis=1)
def generate_clean_filenames(filename):
  folders = filename.split("\\")
  prefix = folders[1].split(".")
  return "data_adversarial_attacked\\" + prefix[0] + "_Clean.png"
data_adversarial['clean_file'] = data_adversarial['filepath'].apply(generate_clean_filenames)
###

from sklearn.utils import shuffle

import numpy as np
import cv2
import os
import pandas as pd

def compute_difference_images_from_df(df, scale_factor=3.0):
    """
    Compute difference images by subtracting each attack image from its corresponding clean image.

    Args:
        df: Pandas DataFrame containing 'filepath' (image paths) and 'attack' (attack labels).
        scale_factor: Factor to scale the difference images for better visualization.

    Returns:
        - difference_images: Computed raw difference images.
        - clipped_difference_images: Clipped difference images for visualization.
        - original_images: Clean images from the dataset.
        - adversarial_images: Adversarial images from the dataset.
        - attack_labels: Attack labels assigned based on the file naming convention.
        - scale_factor: Scaling factor used for visualization.
    """

    # Dictionary to store clean images for each base identifier
    clean_images = {}

    # Lists to store computed results
    difference_images = []
    clipped_difference_images = []
    original_images = []
    adversarial_images = []
    attack_labels = []

    # Sort DataFrame by filepath to ensure order
    df = df.sort_values(by="filepath")



    # Step 2: Compute difference images
    for index, row in tqdm(df.iterrows()):
        attacked_image = cv2.imread(row['attacked_file'])
        clean_image = cv2.imread(row['clean_file'])
        diff_img = (attacked_image - clean_image) #* scale_factor
        folders = row['attacked_file'].split('\\')
        cv2.imwrite('difference_images\\'+ folders[1], diff_img)







# Compute and shuffle difference images
# Compute and shuffle difference images for training data
compute_difference_images_from_df(
    data_adversarial, scale_factor=3.0
)


def generate_diff_filenames(filename):
  folders = filename.split("\\")
  return "final_difference_images\\" + folders[1]
data_attack_classifier['diff_file'] = data_attack_classifier['attacked_file'].apply(generate_diff_filenames)
data_attack_classifier['label_attack'] = data_attack_classifier['label'].astype(str) + "_" + data_attack_classifier['attack']
data_attack_classifier_train, data_attack_classifier_test = train_test_split(data_attack_classifier, test_size=0.2, random_state=seed, shuffle=True, stratify=data_attack_classifier['label_attack'])
# Define and train a model on difference images
input_shape = (224, 224, 3) #EfficientNetV2B0 model input shape

import tensorflow as tf
from tensorflow.keras.applications import efficientnet_v2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras import optimizers

'''
# ✅ Function to create the EfficientNet model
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



#model.summary()
#print("\n")

# Callbacks
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Define callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)

# Data Augmentation for Difference Images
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



# Train the difference image model with augmented difference images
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

# Define a directory to save the model
model_save_path = "saved_models/difference_image_model.keras"

# Ensure the directory exists
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

# Save the model in the new Keras format
difference_model.save(model_save_path)

print(f"Model saved successfully at {model_save_path}")

'''