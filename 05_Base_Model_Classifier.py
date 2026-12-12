#Done in google colab
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, BatchNormalization, Flatten, Dropout, Activation, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.applications import efficientnet_v2
from tensorflow.keras.datasets import cifar10

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
seed = 2022
np.random.seed(seed)
tf.random.set_seed(seed)
(train_data, train_label), (test_data, test_label) = cifar10.load_data()

train_data = train_data.astype("float32")
test_data = test_data.astype("float32")

cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
train_labels_list = [cifar10_classes[x[0]] for x in train_label]
test_labels_list = [cifar10_classes[x[0]] for x in test_label]
import cv2
!mkdir cifar
for i, image in enumerate(train_data):
    cv2.imwrite("cifar/cifar%05d.png"%i, image)
import glob
files = sorted([i for i in glob.glob("cifar//*")])
dataframe = pd.DataFrame({"filepath":files, "label":train_labels_list})

import glob
files = sorted([i for i in glob.glob("cifar//*")])
dataframe = pd.DataFrame({"filepath":files, "label":train_labels_list})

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
def generate_attacked_filenames(filename, attack):
  folders = filename.split("/")
  prefix = folders[1].split(".")
  return "attacked_classifier_attacked/" + prefix[0] + "_" + attack + "." + prefix[1]
data_attack_classifier['attacked_file'] = data_attack_classifier.apply(lambda x: generate_attacked_filenames(x['filepath'], x['attack']), axis=1)
def generate_clean_filenames(filename):
  folders = filename.split("/")
  prefix = folders[1].split(".")
  return "attacked_classifier_attacked/" + prefix[0] + "_Clean.png"
data_attack_classifier['clean_file'] = data_attack_classifier['filepath'].apply(generate_clean_filenames)
def generate_diff_filenames(filename):
  folders = filename.split("\\")
  return "difference_images\\" + folders[1]
data_attack_classifier['label_attack'] = data_attack_classifier['label'].astype(str) + "_" + data_attack_classifier['attack']
data_attack_classifier_train, data_attack_classifier_test = train_test_split(data_attack_classifier, test_size=0.2, random_state=seed, shuffle=True, stratify=data_attack_classifier['label_attack'])
data_adversarial['label_attack'] = data_adversarial['label'].astype(str) + "_" + data_adversarial['attack']
train_df, test_df = train_test_split(data_adversarial, test_size=0.2, random_state=seed, shuffle=True, stratify=data_adversarial['label_attack'])
sorted_test_df = []
for attack in attack_labels:
  sorted_test_df.append(test_df[test_df['attack'] == attack])
sorted_test_df = pd.concat(sorted_test_df)
batch_size = 32 
target_size = (224,224)

train_gen = ImageDataGenerator(rotation_range=15, width_shift_range=0.2, zoom_range=0.2, horizontal_flip=True)
train_generator = train_gen.flow_from_dataframe(
    data_base,
    x_col="filepath",
    y_col="label",
    target_size=target_size,
    batch_size=batch_size,
)
batch_size = 32 
target_size = (224,224)

valid_gen = ImageDataGenerator()
valid_generator = valid_gen.flow_from_dataframe(
    data_extra,
    x_col="filepath",
    y_col="label",
    target_size=target_size,
    batch_size=batch_size,
    shuffle=False
)
input_shape = (224, 224, 3) 
num_classes = 10

def build_model():
    base_model = efficientnet_v2.EfficientNetV2B0(input_shape=(224,224,3),include_top=False,weights='imagenet')
    keras_model = tf.keras.Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])
    return keras_model
model = build_model()

plateau = ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=1, verbose=1)
earlystopping = EarlyStopping(monitor="val_loss", patience=3, verbose=1)

model.compile(optimizer=optimizers.SGD(learning_rate=0.01, momentum=0.9),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

history = model.fit(train_generator,
                    epochs=10,
                    validation_data=valid_generator,
                    callbacks=[plateau, earlystopping]
                   )

model.save("EfficientNetV2BaseModel93.keras")
base_model_path = r"EfficientNetV2BaseModel93.keras"

print("Loading the base model...")
cifar10_model = tf.keras.models.load_model(base_model_path)
print("Base model loaded successfully.")
