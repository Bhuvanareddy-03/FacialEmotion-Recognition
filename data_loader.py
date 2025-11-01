# data_loader.py
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def get_data_generators(base_dir='emotion_dataset', img_size=(48, 48), batch_size=64):
    datagen = ImageDataGenerator(rescale=1./255)

    train = datagen.flow_from_directory(
        f'{base_dir}/train',
        target_size=img_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=True
    )

    test = datagen.flow_from_directory(
        f'{base_dir}/test',
        target_size=img_size,
        color_mode='grayscale',
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )

    return train_gen, test_gen