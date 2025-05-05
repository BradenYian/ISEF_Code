import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from cleverhans.tf2.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.tf2.attacks.projected_gradient_descent import projected_gradient_descent
from cleverhans.tf2.attacks.basic_iterative_method import basic_iterative_method
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.ensemble import RandomForestClassifier
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import glob

import pandas as pd
import numpy as np
import cv2
from sklearn.model_selection import train_test_split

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

def generate_diff_filenames(filename):
  folders = filename.split("\\")
  return "difference_images\\" + folders[1]
data_attack_classifier['diff_file'] = data_attack_classifier['attacked_file'].apply(generate_diff_filenames)
data_attack_classifier['label_attack'] = data_attack_classifier['label'].astype(str) + "_" + data_attack_classifier['attack']
train_df, test_df = train_test_split(data_attack_classifier, test_size=0.2, random_state=seed, shuffle=True, stratify=data_attack_classifier['label_attack'])
# Define and train a model on difference images
input_shape = (224, 224, 3) #EfficientNetV2B0 model input shape
from tensorflow.keras.preprocessing.image import ImageDataGenerator




batch_size = 256 #maybe you want to try making this higher like sqrt of 37500
target_size = (224,224)
train_gen = ImageDataGenerator(rotation_range=15, width_shift_range=0.2, zoom_range=0.2, horizontal_flip=True)
train_generator = train_gen.flow_from_dataframe(
    train_df,
    x_col="diff_file",
    y_col="attack",
    target_size=target_size,
    batch_size=batch_size,
)

valid_gen = ImageDataGenerator()
valid_generator = valid_gen.flow_from_dataframe(
    test_df,
    x_col="diff_file",
    y_col="attack",
    target_size=target_size,
    batch_size=batch_size,
    shuffle=False
)


# Train Autoencoder
def create_autoencoder_with_accuracy(input_shape):
    inputs = tf.keras.Input(shape=input_shape)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.MaxPooling2D((2, 2), padding='same')(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    encoded = layers.MaxPooling2D((2, 2), padding='same')(x)

    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.UpSampling2D((2, 2))(x)
    decoded = layers.Conv2D(3, (3, 3), activation='sigmoid', padding='same')(x)

    autoencoder = models.Model(inputs, decoded)
    autoencoder.compile(optimizer='adam', loss='mse', metrics=['accuracy'])
    return autoencoder

autoencoder = create_autoencoder_with_accuracy(input_shape=(224, 224, 3))



# Train Autoencoder and Track Metrics
history = autoencoder.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=3,
    batch_size=128
)
plt.figure(figsize=(12, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Autoencoder Training Metrics')
plt.xlabel('Epochs')
plt.ylabel('Loss/Accuracy')
plt.legend()
plt.grid()
plt.show()
# Extract encoder
encoder = tf.keras.Model(inputs=autoencoder.input, outputs=autoencoder.get_layer(index=3).output)

# Compute Reconstruction Errors and Features
# Compute Reconstruction Errors and Features
# Compute Reconstruction Errors and Activation Anomalies
def compute_reconstruction_error(autoencoder, x):
    reconstructed = autoencoder.predict(x)
    return np.mean(np.square(x - reconstructed), axis=(1, 2, 3))  # Reconstruction error per sample

def subset_scanning(encoder, x, threshold=0.5):
    activations = encoder.predict(x)  # Encoder activations
    anomaly_score = np.mean(activations, axis=(1, 2, 3))  # Average activation per sample
    return anomaly_score

# Compute features for training and testing
train_reconstruction_errors = compute_reconstruction_error(autoencoder, x_train_combined)
test_reconstruction_errors = compute_reconstruction_error(autoencoder, x_test_combined)

train_activation_anomalies = subset_scanning(encoder, x_train_combined)
test_activation_anomalies = subset_scanning(encoder, x_test_combined)

# Combine features for classification
train_features = np.column_stack((train_reconstruction_errors, train_activation_anomalies))
test_features = np.column_stack((test_reconstruction_errors, test_activation_anomalies))

# Align features with attack labels
train_labels = train_df['attack']
test_labels = test_df['attack']

# Encode attack labels to numeric values
label_to_index = {label: idx for idx, label in enumerate(attack_labels)}
train_labels_numeric = train_labels.map(label_to_index).values
test_labels_numeric = test_labels.map(label_to_index).values

# Train and Evaluate Random Forest Classifier
clf = RandomForestClassifier(random_state=42)
clf.fit(train_features, train_labels_numeric)

y_pred = clf.predict(test_features)
np.save('Control_predicted_labels.npy', y_pred)
# Confusion Matrix and Accuracy
cm = confusion_matrix(test_labels_numeric, y_pred, labels=range(len(attack_labels)))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=attack_labels)
disp.plot(cmap='Blues', xticks_rotation=45)
plt.title("Confusion Matrix (Adversarial Attack Classification)")
plt.show()

# Per-Class and Overall Accuracy
per_class_accuracy = cm.diagonal() / cm.sum(axis=1)
overall_accuracy = np.trace(cm) / np.sum(cm)

print("\nPer-Class Accuracy:")
for label, acc in zip(attack_labels, per_class_accuracy):
    print(f"{label}: {acc:.4f}")

print(f"\nOverall Accuracy: {overall_accuracy:.4f}")


# Create Binary Labels for Classification
train_is_attack = train_df['attack'] != 'Clean'
test_is_attack = test_df['attack'] != 'Clean'

# Train Random Forest on Binary Classification
clf_binary = RandomForestClassifier(random_state=42)
clf_binary.fit(train_features, train_is_attack)

# Predict and Evaluate
y_pred_binary = clf_binary.predict(test_features)
cm_binary = confusion_matrix(test_is_attack, y_pred_binary, labels=[0, 1])



