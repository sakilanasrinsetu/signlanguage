import numpy as np
import pandas as pd
import tensorflow as tf
import os
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm


# .....***..... Import Image Folder .....***.....
path = 'ImagePro'
files = os.listdir(path)
print('ffffffffffff')
# .....***..... List of Files in Path .....***.....
# Sort Path From A-Y

files.sort()
print(files)

# Create List Of Image and Label
image_array = []
label_array = []

# Loop For Through each files in files


for i in tqdm(range(len(files))):

    # List of image in Each Folder

    sub_files = os.listdir(path+"/"+files[i])

    # let's check length of each folder
    # print(len(sub_files))

    for j in range(len(sub_files)):
        # path od each path
        # Example: imagepro/A/Imange_name1.jpg

        file_path = path+'/'+files[i]+"/"+sub_files[j]
        # Read each image

        image = cv2.imread(file_path)
        # resize image by 96X96

        image = cv2.resize(image,(96,96))

        # Convert BGB image to RGB  image
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Add this image at image_array
        image_array.append(image)

        # Add Label to LAbel_array
        # i is number from 0 to len(files)-1

        # Os we Can user it as label
        label_array.append(i)

image_array=np.array(image_array)
label_array=np.array(label_array, dtype="float")

# Split The Dataset into test and train
#
from sklearn.model_selection import train_test_split

# Output
X_train, X_test, Y_train, Y_test =train_test_split(image_array,label_array
                                                    , test_size=0.15)


# Pore Add Hoyeche Start
# to free memory
import gc
gc.collect()
# Pore Add Hoyeche ENT

# X_train will have 85% of image
# X_test will have 15% of image

# Create a Model






from keras import layers, callbacks, utils, applications, optimizers
from keras.models import Sequential, Model, load_model

model=Sequential()
# Add Pretrained models to Sequential Model
# I will use EfficientNet80  model, u Can try different model
pretrained_model=tf.keras.applications.EfficientNetB0(input_shape=(96,96,3),include_top=False)
model.add(pretrained_model)

# Add Pooling to model
model.add(layers.GlobalAveragePooling2D())

# add dropout to model
# We add dropout to increase accuracy by reduce overfitting
model.add(layers.Dropout(0.3))
# Finally, we will add dense layer as an output
model.add(layers.Dense(1))
# For some tensorflow version we required to build model
model.build(input_shape=(None, 96,96,3))


# to see model summary
model.summary()


# Save And Run
# Still Successfully Working






# Compile Model
# Foe loss increase
model.compile(optimizer="adam",loss="mae",metrics=["mae"])

# create a checkpoint to save best accuracy model
ckp_path="trained_model/model"
model_checkpoint=tf.keras.callbacks.ModelCheckpoint(
                                        filepath=ckp_path,
                                        monitor='val_mae',
                                        mode= 'auto',
                                        save_best_only=True,
                                        save_weights_only=True
                                        )
# monitor: monitor validation mae loss to save model
# model: Use to Select save when it is minimum or maximum
# It has 3 option: "min", "max", or "auto"
#for us you can select either "min" or "auto"
# When val_mae reduce model will be saves
# save_best_only: false -> It will save all model
# save_weight_only: Save only weight


# Create Learning rate reduce to reduce lr when accuracy does not improve

reduce_lr=tf.keras.callbacks.ReduceLROnPlateau(
                                            factor=0.9,
                                            monitor="val_mae",
                                            model="auto",
                                            cooldown=0,
                                            patience=5,
                                            verbose=1,
                                            min_lr=1e-6
                                            )
# factor: when it is reduce next lr will be 0.9 times of current
# next lr= 0.9* current lr

# patience = x
# reduce lr after x epoch accuracy does not improve
# verbose: show it after every epoch

# min_lr: minimum learning rate
# start Training model
Epochs=100
Batch_Size=32
# Select batch size according to your Graphics card
#
# x_train , x_test, Y_train, y_test
history=model.fit(
				X_train,
				Y_train,
				validation_data=(X_test,Y_test),
				batch_size=Batch_Size,
				epochs=Epochs,
				callbacks=[model_checkpoint,reduce_lr]
				)
# Before training you can delete image_array and label_array to increases ram memory
    # For Test Line
print('Successfully Import All Dependency')