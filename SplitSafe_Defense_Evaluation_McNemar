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


train_data = train_data.astype("float32")
test_data = test_data.astype("float32")
cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
train_labels_list = [cifar10_classes[x[0]] for x in train_label]
test_labels_list = [cifar10_classes[x[0]] for x in test_label]


import cv2
train_data.shape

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


base_model_path = r"C:\Users\eyian\Downloads\EfficientNetV2BaseModel (1).keras"
diff_model_path = r"C:\Users\eyian\saved_models\difference_image_model.keras"

print("Loading the base model...")
cifar10_model = tf.keras.models.load_model(base_model_path)
print("Base model loaded successfully.")
print("Loading the diff model...")
diff_model = tf.keras.models.load_model(diff_model_path)
print("diff model loaded successfully.")


cifar10_classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]



clean_test = data_adversarial[data_adversarial['attack'] == 'Clean'] 


batch_size = 256 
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


print("Validating base model...")
y_pred = cifar10_model.predict(test_generator)
int2str = {v: k for k, v in test_generator.class_indices.items()}
y_pred = [int2str[x] for x in np.argmax(y_pred, axis=1)]
base_model_accuracy = accuracy_score(clean_test['label'], y_pred)
print(f"Base Model Accuracy on Test Data: {base_model_accuracy:.2%}")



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

results_summary = []



# Loop 47 times
for iteration in range(1, 2):
    print(f"\nStarting Iteration {iteration}/47...\n")

    attack_val_accuracies = []  
    y_true_test = []  
    y_pred_test = []  

    trained_models = {}
    for attack in attack_labels:
        if attack == 'Clean':
            model = tf.keras.models.clone_model(cifar10_model)
            model.set_weights(cifar10_model.get_weights())
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            attack_train = train_df[train_df['attack'] == attack] 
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
            test_labels = attack_train['label'].values 
            clean_pred_val = model.predict(train_generator)
            int2str = {v: k for k, v in test_generator.class_indices.items()}
            clean_pred_val = [int2str[x] for x in np.argmax(clean_pred_val, axis=1)]
            attack_val_accuracies.append(accuracy_score(clean_pred_val, test_labels))

            test_labels = attack_test['label'].values  
            clean_pred_test = model.predict(test_generator)
            y_true_test.extend(test_labels)
            int2str = {v: k for k, v in test_generator.class_indices.items()}
            clean_pred_test = [int2str[x] for x in np.argmax(clean_pred_test, axis=1)]

            y_pred_test.extend(clean_pred_test)
            
        else:

            print(f"\nTraining Model for {attack}...")


       
            attack_train = train_df[train_df['attack'] == attack]


            combined = pd.concat([attack_train, clean_train], ignore_index=True)
            combined_train, combined_valid = train_test_split(combined, test_size=0.2, random_state=42, stratify=combined['label_attack'])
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


            model = tf.keras.models.clone_model(cifar10_model)
            model.set_weights(cifar10_model.get_weights())
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            

            history = model.fit(
                train_generator,
                validation_data=valid_generator,
                epochs=3, batch_size=batch_size, verbose=1,

                callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)]
            )
            
            trained_models[attack] = model
            

 
            highest_val_accuracy = max(history.history["val_accuracy"])
            attack_val_accuracies.append(highest_val_accuracy)


            test_labels = combined_test['label'].values  
            y_true_test.extend(test_labels)
            current_y_pred = model.predict(test_generator)
            int2str = {v: k for k, v in test_generator.class_indices.items()}
            current_y_pred = [int2str[x] for x in np.argmax(current_y_pred, axis=1)]
            y_pred_test.extend(current_y_pred)
            test_acc = accuracy_score(test_labels, current_y_pred)
            print(f"{attack} Model Accuracy on Test Set: {test_acc:.2%}")


            
    experimental_method_val_accuracy = np.mean(attack_val_accuracies)


    experimental_method_test_accuracy = accuracy_score(y_true_test, y_pred_test)
    print(experimental_method_val_accuracy)
    print(experimental_method_test_accuracy)


    from tensorflow.keras.utils import to_categorical
    from sklearn.metrics import accuracy_score


    print("\nPreparing reduced training data for the Control Model...")


    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    import numpy as np
    import os



    target_samples_per_attack = len(train_df) // len(attack_labels)  
    total_target_samples = target_samples_per_attack * len(attack_labels)

    train_df_shuffled = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

    selected_images = []
    selected_labels = []
    selected_attack_types = []



    n_attacks = len(attack_labels)
    
    total_samples = len(train_df[train_df['attack'] == 'FGSM'])  

    samples_per_attack = total_samples // len(attack_labels)

   
    extra_train_df, balanced_train_df  = train_test_split(train_df, test_size=1/6, random_state=seed, shuffle=True, stratify=train_df['label_attack'])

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
    

    control_predictions = control_model.predict(test_generator)

    int2str = {v: k for k, v in test_generator.class_indices.items()}
    y_pred_control = [int2str[i] for i in np.argmax(control_predictions, axis=1)]

    y_true_control = test_df['label'].tolist()

    control_test_accuracy = accuracy_score(y_true_control, y_pred_control)
    print(f"Control Model Accuracy on Test Data: {control_test_accuracy:.2%}")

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


iteration_result = {
    "Iteration": iteration,
    "Control Model Test (Out of Domain)": control_test_accuracy,
    "Experimental Method Test (Out of Domain)": experimental_method_test_accuracy,
}


results_summary.append(iteration_result)


print(f"Finished Iteration {iteration}\n")


results_df = pd.DataFrame(results_summary)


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

