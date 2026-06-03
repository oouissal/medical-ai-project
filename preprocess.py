from tensorflow.keras.preprocessing.image import ImageDataGenerator

train_path = r"C:\Users\OUISSAL\Desktop\s8\IA\Medical_Project\dataset\chest_xray\train"
test_path  = r"C:\Users\OUISSAL\Desktop\s8\IA\Medical_Project\dataset\chest_xray\test"

# TRAIN (avec augmentation)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

# TEST (sans augmentation)
test_datagen = ImageDataGenerator(
    rescale=1./255
)
# LOAD DATA
train_data = train_datagen.flow_from_directory(
    train_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

test_data = test_datagen.flow_from_directory(
    test_path,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)
# VERIFICATION
print("Classes:", train_data.class_indices)