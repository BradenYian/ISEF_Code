import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# @title Imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import glob
import tensorflow as tf
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
from tqdm import tqdm
from cleverhans.tf2.attacks.fast_gradient_method import fast_gradient_method
from cleverhans.tf2.attacks.projected_gradient_descent import projected_gradient_descent
from cleverhans.tf2.attacks.basic_iterative_method import basic_iterative_method


from art.attacks.evasion import FastGradientMethod, CarliniL2Method, ProjectedGradientDescent, DeepFool, BasicIterativeMethod
from cleverhans.tf2.attacks import carlini_wagner_l2
from sklearn.model_selection import train_test_split
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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

files = sorted([i for i in glob.glob("cifar//*")])
dataframe = pd.DataFrame({"filepath":files, "label":train_labels_list})
#dataframe
data_temp, data_extra = train_test_split(dataframe, test_size=0.04, random_state=seed, shuffle=True, stratify=dataframe['label'])
data_temp, data_adversarial = train_test_split(data_temp, test_size=0.375, random_state=seed, shuffle=True, stratify=data_temp['label'])
#data_adversarial = data_adversarial.iloc[:15000,:]
data_base, data_attack_classifier = train_test_split(data_temp, test_size=0.4, random_state=seed, shuffle=True, stratify=data_temp['label'])
data_attack_classifier = pd.concat([data_attack_classifier]*6, ignore_index=True)
data_attack_classifier = data_attack_classifier.sort_values(by=['label', 'filepath'])
#attack_labels = ['FGSM', 'PGD', 'Custom C&W', 'BIM', 'Clean']
attack_labels = ['FGSM', 'PGD', 'Custom C&W', 'Custom DeepFool', 'BIM', 'Clean']

data_attack_classifier['attack'] = attack_labels*12000
data_attack_classifier = data_attack_classifier.sample(frac=1, random_state=seed)
data_adversarial = data_adversarial.sort_values(by='label')
data_adversarial['attack'] = attack_labels*3000
data_adversarial = data_adversarial.sample(frac=1, random_state=seed)
data_attack_classifier

adversarial_dir = r"C:\Users\eyian\data_adversarial_attacked"

def attacked_file(row):
    base = os.path.basename(row['filepath']).split(".")[0]
    return os.path.join(adversarial_dir, f"{base}_{row['attack']}.png")



data_adversarial['attacked_file'] = data_adversarial.apply(attacked_file, axis=1)


data_adversarial['label_attack'] = data_adversarial['label'].astype(str) + "_" + data_adversarial['attack']
train_df, test_df = train_test_split(data_adversarial, test_size=0.2, random_state=seed, shuffle=True, stratify=data_adversarial['label_attack'])

sorted_test_df = []
for attack in attack_labels:
  sorted_test_df.append(test_df[test_df['attack'] == attack])
test_df = pd.concat(sorted_test_df)
attack_labels = ['FGSM', 'PGD', 'Custom C&W', 'BIM', 'Clean']
#add whcih ones you want
def generate_diff_filenames(filename):
  folders = filename.split("\\")
  return  '\\'.join(folders[:3]) + "\\difference_images\\" + '\\'.join(folders[4:])

data_attack_classifier['attacked_file'] = data_attack_classifier.apply(attacked_file, axis=1)

data_attack_classifier['diff_file'] = data_attack_classifier['attacked_file'].apply(generate_diff_filenames)
'''
def generate_diff_filenames(filename):
  folders = filename.split("\\")
  return  '\\'.join(folders[:3]) + "\\final_difference_images\\" + '\\'.join(folders[4:])
data_adversarial['diff_file'] = data_adversarial['attacked_file'].apply(generate_diff_filenames)
'''
import cv2
print(data_attack_classifier)
print(data_adversarial)


import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score


# Define file paths for required files
base_model_path = r"C:\Users\eyian\Downloads\EfficientNetV2BaseModel (1).keras"
diff_model_path = r"C:\Users\eyian\saved_models\difference_image_model.keras"

# Load the pretrained CIFAR-10 base model
print("Loading the base model...")
cifar10_model = tf.keras.models.load_model(base_model_path)
print("Base model loaded successfully.")
print("Loading the diff model...")
diff_model = tf.keras.models.load_model(diff_model_path)
print("diff model loaded successfully.")


cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]



clean_test = data_adversarial[data_adversarial['attack'] == 'Clean'] 


batch_size = 256 #maybe you want to try making this higher like sqrt of 37500
target_size = (224,224)
test_gen = ImageDataGenerator()
test_generator = test_gen.flow_from_dataframe(
        clean_test,
        x_col="attacked_file",
        y_col="label",
        target_size=target_size,
        batch_size=batch_size,
        shuffle=False
    )


# Predict on test images and calculate accuracy for validation
print("Validating base model...")
y_pred = cifar10_model.predict(test_generator)
int2str = {v: k for k, v in test_generator.class_indices.items()}
y_pred = [int2str[x] for x in np.argmax(y_pred, axis=1)]
base_model_accuracy = accuracy_score(clean_test['label'], y_pred)
print(f"Base Model Accuracy on Test Data: {base_model_accuracy:.2%}")


'''
test_gen = ImageDataGenerator()
test_generator = test_gen.flow_from_dataframe(
    data_attack_classifier, #data_adversarial replace it
    x_col="diff_file",
    y_col="attack",
    target_size=target_size,
    batch_size=batch_size,
    shuffle=False
)

# Predict on test images and calculate accuracy for validation

print("Validating diff model...")
y_pred = diff_model.predict(test_generator)
int2str = {v: k for k, v in test_generator.class_indices.items()}
y_pred = [int2str[x] for x in np.argmax(y_pred, axis=1)]
diff_model_accuracy = accuracy_score(data_attack_classifier['attack'], y_pred)
print(f"Diff Model Accuracy on Train Data: {diff_model_accuracy:.2%}")
'''
#data_adversarial['predicted_attack'] = y_pred # UNCOMMENT THIS
clean_train = train_df[train_df['attack'] == 'Clean']
clean_test = test_df[test_df['attack'] == 'Clean']
class SaveBestModel(tf.keras.callbacks.Callback):
    def __init__(self, save_best_metric='val_loss', this_max=False):
        self.save_best_metric = save_best_metric
        self.max = this_max
        if this_max:
            self.best = float('-inf')
        else:
            self.best = float('inf')


    def on_epoch_end(self, epoch, logs=None):
        metric_value = logs[self.save_best_metric]
        if self.max:
            if metric_value > self.best:
                self.best = metric_value
                self.best_weights = self.model.get_weights()


        else:
            if metric_value < self.best:
                self.best = metric_value
                self.best_weights= self.model.get_weights()


save_best_model = SaveBestModel()

from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Initialize a DataFrame to store results for all iterations
results_summary = []



# Loop 47 times
for iteration in range(1, 2):
    print(f"\nStarting Iteration {iteration}/47...\n")


    # Place your code block here for imports to training and evaluation.


    # Initialize lists to store metrics
    attack_val_accuracies = []  # Highest validation accuracy for each attack model
    y_true_test = []  # Ground truth for out-of-domain test
    y_pred_test = []  # Predictions for out-of-domain test




   
    # Train models for each attack type
    trained_models = {}
    for attack in attack_labels:
        if attack == 'Clean':
            model = tf.keras.models.clone_model(cifar10_model)
            model.set_weights(cifar10_model.get_weights())
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            attack_train = train_df[train_df['attack'] == attack] #replace iwth attack for real labels
            attack_test = test_df[test_df['attack'] == attack]
            train_gen = ImageDataGenerator()
            train_generator = train_gen.flow_from_dataframe(
                attack_train,
                x_col="attacked_file",
                y_col="label",
                target_size=target_size,
                batch_size=batch_size,
                shuffle=False
            )
            test_gen = ImageDataGenerator()
            test_generator = test_gen.flow_from_dataframe(
                attack_test,
                x_col="attacked_file",
                y_col="label",
                target_size=target_size,
                batch_size=batch_size,
                shuffle=False
            )
            test_labels = attack_train['label'].values  # Ground truth labels
            clean_pred_val = model.predict(train_generator)
            int2str = {v: k for k, v in test_generator.class_indices.items()}
            clean_pred_val = [int2str[x] for x in np.argmax(clean_pred_val, axis=1)]
            attack_val_accuracies.append(accuracy_score(clean_pred_val, test_labels))

            test_labels = attack_test['label'].values  # Ground truth labels
            clean_pred_test = model.predict(test_generator)
            y_true_test.extend(test_labels)
            int2str = {v: k for k, v in test_generator.class_indices.items()}
            clean_pred_test = [int2str[x] for x in np.argmax(clean_pred_test, axis=1)]

            y_pred_test.extend(clean_pred_test)
            
        else:

            print(f"\nTraining Model for {attack}...")


            # Filter training data for the current attack
            attack_train = train_df[train_df['attack'] == attack]


            # Add clean images to the training data
            combined = pd.concat([attack_train, clean_train], ignore_index=True)
            combined_train, combined_valid = train_test_split(combined, test_size=0.2, random_state=42, stratify=combined['label_attack'])
            # Evaluate on out-of-domain test data
            attack_test = test_df[test_df['attack'] == attack]
            combined_test = attack_test
            
            train_gen = ImageDataGenerator(
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                zoom_range=0.1,
                horizontal_flip=True,
                fill_mode='nearest'
            )

            train_generator = train_gen.flow_from_dataframe(
                combined_train,
                x_col="attacked_file",
                y_col="label",
                target_size=target_size,
                batch_size=batch_size,
                shuffle=False
            )


            valid_gen = ImageDataGenerator()
            valid_generator = valid_gen.flow_from_dataframe(
                combined_valid,
                x_col="attacked_file",
                y_col="label",
                target_size=target_size,
                batch_size=batch_size,
                shuffle=False
            )


            test_gen = ImageDataGenerator()
            test_generator = test_gen.flow_from_dataframe(
                combined_test,
                x_col="attacked_file",
                y_col="label",
                target_size=target_size,
                batch_size=batch_size,
                shuffle=False
            )


            # Create and train the model
            model = tf.keras.models.clone_model(cifar10_model)
            model.set_weights(cifar10_model.get_weights())
    #        for i in range (30):
    #            model.layers[i].trainable = False
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            
#            model.summary()
            
            history = model.fit(
                train_generator,
                validation_data=valid_generator,
                epochs=3, batch_size=batch_size, verbose=1,
    #            validation_split=0.2,
                callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)]
            )
            
            trained_models[attack] = model
            

            # Record the highest validation accuracy for this attack model
            highest_val_accuracy = max(history.history["val_accuracy"])
#            highest_val_accuracy = 0.1
            attack_val_accuracies.append(highest_val_accuracy)


            test_labels = combined_test['label'].values  # Ground truth labels
            y_true_test.extend(test_labels)
    #        print(test_labels)
            current_y_pred = model.predict(test_generator)
            int2str = {v: k for k, v in test_generator.class_indices.items()}
            current_y_pred = [int2str[x] for x in np.argmax(current_y_pred, axis=1)]
            y_pred_test.extend(current_y_pred)
            test_acc = accuracy_score(test_labels, current_y_pred)
            print(f"{attack} Model Accuracy on Test Set: {test_acc:.2%}")

    #       print(current_y_pred)

        # Calculate the average highest validation accuracy across all attack models
            
    experimental_method_val_accuracy = np.mean(attack_val_accuracies)


        # Calculate overall accuracy on out-of-domain test dataset for all attack models
    experimental_method_test_accuracy = accuracy_score(y_true_test, y_pred_test)
    print(experimental_method_val_accuracy)
    print(experimental_method_test_accuracy)


        #import numpy as np
    from tensorflow.keras.utils import to_categorical
    from sklearn.metrics import accuracy_score


    # Control Model: Train on reduced training data (one attack per image)
    print("\nPreparing reduced training data for the Control Model...")


    # Define attack types
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    import numpy as np
    import os



    # Attack labels and parameters
    target_samples_per_attack = len(train_df) // len(attack_labels)  # Balanced count per attack
    total_target_samples = target_samples_per_attack * len(attack_labels)

    # Shuffle DataFrame to randomize
    train_df_shuffled = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Initialize selection containers
    selected_images = []
    selected_labels = []
    selected_attack_types = []


    # Define how many attacks and calculate per-attack sample count

    n_attacks = len(attack_labels)
    # Step 1: How many total samples should the control model get?
    # Match the number of samples used by one attack type
    total_samples = len(train_df[train_df['attack'] == 'FGSM'])  # or any one attack

    # Step 2: How many per attack?
    samples_per_attack = total_samples // len(attack_labels)

    # Step 3: Draw balanced data
   
    extra_train_df, balanced_train_df  = train_test_split(train_df, test_size=1/6, random_state=seed, shuffle=True, stratify=train_df['label_attack'])
    #balanced_train_df = balanced_train_df[balanced_train_df['attack'] != 'Clean']
    #if I want to include clean comment this out
#    extra_test_df, balanced_test_df  = train_test_split(train_df, test_size=1/6, random_state=seed, shuffle=True, stratify=train_df['label_attack'])

        # Create a balanced test set for the control model

    train_gen = ImageDataGenerator()
    train_generator = train_gen.flow_from_dataframe(
        balanced_train_df,
        x_col="attacked_file",
        y_col="label",
        target_size=target_size,
        batch_size=batch_size,
        shuffle=False
    )

    valid_gen = ImageDataGenerator()
    valid_generator = valid_gen.flow_from_dataframe(
        extra_train_df,
        x_col="attacked_file",
        y_col="label",
        target_size=target_size,
        batch_size=batch_size,
        shuffle=False
    )

    test_gen = ImageDataGenerator()
    test_generator = test_gen.flow_from_dataframe(
        test_df,
        x_col="attacked_file",
        y_col="label",
        target_size=target_size,
        batch_size=batch_size,
        shuffle=False
    )

    # Train the control model
    print("\nTraining the Control Model...")
    control_model = tf.keras.models.clone_model(cifar10_model)
    control_model.set_weights(cifar10_model.get_weights())
    control_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    control_model.fit(
        train_generator,
        epochs=3,
        validation_data=valid_generator,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
        verbose=1
    )
    
    # Evaluate on test data
    # Predict using the control model
    control_predictions = control_model.predict(test_generator)

    # Map predicted indices to string labels
    int2str = {v: k for k, v in test_generator.class_indices.items()}
    y_pred_control = [int2str[i] for i in np.argmax(control_predictions, axis=1)]

    # Get the true labels from the dataframe
    y_true_control = test_df['label'].tolist()

    # Calculate accuracy
    control_test_accuracy = accuracy_score(y_true_control, y_pred_control)
    print(f"Control Model Accuracy on Test Data: {control_test_accuracy:.2%}")

#    print('checking consistent true labels:', y_true_test == y_true_control)
    count_n = 0
    count_c = 0
    count_e = 0
    count_b = 0
    for i in range (len(y_true_test)):
        '''
        if y_true_test[i] != y_true_control[i]:
            print('MISMATCH')
            print(y_true_test[i], y_true_control[i])
        '''
        if y_true_control[i] == y_pred_control[i]:
            if y_true_test[i] == y_pred_test[i]:
                count_b += 1
            else:
                count_c += 1
        else:
            if y_true_test[i] == y_pred_test[i]:
                count_e += 1
            else:
                count_n += 1
    from statsmodels.stats.contingency_tables import mcnemar
    res = mcnemar([[count_n, count_c],[count_e, count_b]], exact=False)
    print('Chi-squared statistic:',res.statistic)
    print('Pvalue:', res.pvalue)
'''
    # Evaluate the Control Model
    print("\nEvaluating the Control Model on all test data...")
#    all_test_images = np.stack(test_df['adversarial_img'].values)  # Ensure NumPy array
    all_test_labels = test_df['label'].values  # Ground truth labels


    # Train a Regular CIFAR-10 Model on Clean Images Only
    print("\nTraining the Regular CIFAR-10 Model on clean images only...")

    # Step 1: Filter DataFrame for all clean samples
    clean_df = train_df[train_df['attack_method'] == 'Clean'].reset_index(drop=True)

    # Step 2: Set up ImageDataGenerator
    clean_gen = ImageDataGenerator(rescale=1./255)

    # Step 3: Create generator for the clean samples
    clean_generator = clean_gen.flow_from_dataframe(
        clean_df,
        x_col="file_name",
        y_col="label",
        target_size=(224, 224),
        batch_size=len(clean_df),  # Load all clean images in one go
        shuffle=False
    )

    # Step 4: Extract the clean image arrays and labels
    clean_images, clean_labels = next(clean_generator)

    print(f"✅ Loaded {len(clean_images)} clean images from train_df.")





    #  Create and train the Regular CIFAR-10 model
    regular_cifar_model = tf.keras.models.clone_model(cifar10_model)  # Same model architecture
    regular_cifar_model.set_weights(cifar10_model.get_weights())
    regular_cifar_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])


    # Train using only clean images
    history = regular_cifar_model.fit(
        clean_images, clean_labels,  # <- use the loaded data here
        epochs=1,
        batch_size=64,
        verbose=1,
        validation_data=valid_generator,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
    )


    # Evaluate the Regular CIFAR-10 Model on the Attack Test Dataset
    print("\nEvaluating the Regular CIFAR-10 Model on the attack test dataset...")
    attack_test_images = np.stack(test_df['adversarial_img'].values)  # Ensure NumPy array
    attack_test_labels = test_df['image_label'].values  # Ground truth labels
    control_model_val_accuracy = max(control_model.history.history["val_accuracy"])
    control_model_predictions = control_model.predict(all_test_images).argmax(axis=1)
    control_model_test_accuracy = accuracy_score(all_test_labels, control_model_predictions)
    print(f"Control Model Accuracy on Test Data: {control_model_test_accuracy:.2%}")


    # Evaluate the regular model
    regular_cifar_predictions = regular_cifar_model.predict(attack_test_images).argmax(axis=1)
    regular_model_accuracy = accuracy_score(attack_test_labels, regular_cifar_predictions)
    print(f"Regular CIFAR-10 Model Accuracy on Attack Test Dataset: {regular_model_accuracy:.2%}")
'''

# Record results in a dictionary
iteration_result = {
    "Iteration": iteration,
#        "Control Model Val (In Domain)": control_model_val_accuracy,
    "Control Model Test (Out of Domain)": control_test_accuracy,
#        "Experimental Method Val (In Domain)": experimental_method_val_accuracy,
    "Experimental Method Test (Out of Domain)": experimental_method_test_accuracy,
#        "Only Clean Image Model": regular_model_accuracy,
}


    # Append results to summary
results_summary.append(iteration_result)


print(f"Finished Iteration {iteration}\n")


# Convert the results summary into a DataFrame
results_df = pd.DataFrame(results_summary)


# Save the summary to a CSV file
results_df.to_csv("results_summary.csv", index=False)
print("Results have been saved to 'results_summary.csv'.")


print("All iterations completed.")
import pandas as pd
df = pd.read_csv("results_summary.csv")
print(df.head())


# Final save
results_df = pd.DataFrame(results_summary)
results_df.to_csv("results_summary.csv", index=False)
print("Final results have been saved to 'results_summary.csv'.")

