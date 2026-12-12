#Colab
!pip install cleverhans
from cleverhans.tf2.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.tf2.attacks.projected_gradient_descent import projected_gradient_descent
from cleverhans.tf2.attacks.basic_iterative_method import basic_iterative_method
def custom_cw_l2_attack(model_fn, x, y, model):
    x = tf.convert_to_tensor(x, dtype=tf.float32)
    if len(y.shape) == 3:
        y = tf.squeeze(y, axis=1)  # Remove the extra dimension

    delta = tf.Variable(tf.zeros_like(x), trainable=True)
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

    for _ in range(20):  # max_iterations
        with tf.GradientTape() as tape:
            x_adv = tf.tanh(x + delta) / 2 + 0.5
            logits = model_fn(x_adv)

            # Ensure logits has the correct shape
            logits = tf.reshape(logits, [tf.shape(logits)[0], -1])

            real = tf.reduce_sum(y * logits, axis=1)  # Fix: Ensure correct shape
            other = tf.reduce_max((1 - y) * logits, axis=1)

            loss1 = tf.maximum(real - other + 0.2, 0)  # confidence = 0.2
            loss2 = tf.reduce_sum(tf.square(x_adv - x), axis=[1, 2, 3])
            loss = tf.reduce_mean(1.0 * loss1 + loss2)  # c = 1.0

        gradients = tape.gradient(loss, delta)
        optimizer.apply_gradients([(gradients, delta)])

    return (tf.tanh(x + delta) / 2 + 0.5).numpy()
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm
import cv2
import os
batch_size = 128

def process_dataframe(df, dataset_name, save_dir):

        adversarial_data = []

        attack_methods = {
            'Clean': lambda m_fn, x, y: x,
            'FGSM': lambda m_fn, x, y: fast_gradient_method(m_fn, x, eps=0.3, norm=np.inf),
            'PGD': lambda m_fn, x, y: projected_gradient_descent(m_fn, x, eps=0.3, eps_iter=0.03, nb_iter=15, norm=np.inf),
            'Custom C&W': lambda m_fn, x, y: custom_cw_l2_attack(m_fn, x, y, model),
            'Custom DeepFool': lambda m_fn, x, y: deepfool(m_fn, x),
            'BIM': lambda m_fn, x, y: basic_iterative_method(m_fn, x, eps=0.3, eps_iter=0.03, nb_iter=10, norm=np.inf),
        }

        os.makedirs(save_dir, exist_ok=True)

        print(f"\nProcessing {dataset_name} data...")
        for attack_method in attack_methods:
          if attack_method == 'Clean':
            continue
          one_attack = df[df['attack'] == attack_method]
          print(len(one_attack))
          for i in tqdm(range(int(np.ceil(len(one_attack) / batch_size))), desc=f"Generating {attack_method} adversarial examples"):
            original_images = []
            image_labels = []
            for j in range(batch_size):
              if batch_size*i + j >= len(one_attack):
                break
              img_path = one_attack.iloc[batch_size*i + j, 0]
              image_labels.append(one_attack.iloc[batch_size*i + j, 1])

              original_image = cv2.imread(img_path)
              original_image = cv2.resize(original_image, (224, 224))  # Ensure correct size
              original_image = original_image.astype(np.float32) / 255.0  # Normalize
              original_images.append(original_image)
            print(image_labels)
            image_labels = to_categorical(image_labels, num_classes=10)

            if attack_method in attack_methods:
                adversarial_image = attack_methods[attack_method](model_fn, np.array(original_images), image_labels)
            else:
                raise ValueError(f"Unknown attack method: {attack_method}")

            adversarial_image = adversarial_image * 255.0
            adversarial_image = np.clip(adversarial_image, 0, 255).astype(np.uint8)

              # Save adversarial image with attack method in the filename
            for j in range(batch_size):
              if batch_size*i + j >= len(one_attack):
                break
              index = one_attack.index[batch_size*i + j]
              save_path = os.path.join(save_dir, f"cifar{index:05d}_{attack_method.lower()}.png")
              cv2.imwrite(save_path, adversarial_image)'''

process_dataframe(data_attack_classifier, "train", "attacked_classifier_attacked")
process_dataframe(data_adversarial, "test", "data_adversarial_attacked")


cifar10_class_mapping = {
    'airplane': 0,
    'automobile': 1,
    'bird': 2,
    'cat': 3,
    'deer': 4,
    'dog': 5,
    'frog': 6,
    'horse': 7,
    'ship': 8,
    'truck': 9
}

data_attack_classifier['label'] = data_attack_classifier['label'].map(cifar10_class_mapping)
data_adversarial['label'] = data_adversarial['label'].map(cifar10_class_mapping)
cifar10_model = tf.keras.models.load_model("EfficientNetV2BaseModel93.keras")
import tensorflow as tf


def model_fn(x):
    return cifar10_model(x)



aligned_examples = generate_aligned_adversarial_examples(
    model_fn,               
    data_attack_classifier, 
    data_adversarial,       
    cifar10_model           
)
