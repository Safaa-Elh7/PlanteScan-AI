import tensorflow as tf
from pathlib import Path
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# ============================================
# 1️⃣ CHARGEMENT DU DATASET
# ============================================

data_dir = Path("Dataset")

train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

class_names = train_ds.class_names
print(f"✅ {len(class_names)} classes détectées : {class_names}")

# Normalisation
train_ds = train_ds.map(lambda x, y: (x / 255.0, y))
val_ds = val_ds.map(lambda x, y: (x / 255.0, y))

# Mise en cache et préchargement
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

# ============================================
# 1️⃣ bis — DATA AUGMENTATION
# ============================================

# On enrichit artificiellement les données pour rendre le modèle plus robuste
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.1)
])

# On applique l’augmentation dans le modèle
# (pas besoin de modifier le dataset directement)

# ============================================
# 2️⃣ CONSTRUCTION DU MODÈLE CNN (MobileNetV2)
# ============================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.Sequential([
    data_augmentation,  # ✅ ajout ici
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ============================================
# 3️⃣ ENTRAÎNEMENT DU MODÈLE
# ============================================

EPOCHS = 15  # 🔥 augmente à 20 si ton PC le supporte

# ✅ Sauvegarde du meilleur modèle pendant l'entraînement
checkpoint = ModelCheckpoint(
    "best_agroscan_model.h5",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)

# ============================================
# 4️⃣ SAUVEGARDE FINALE DU MODÈLE
# ============================================

model.save("agroscan_model.h5")
print("✅ Modèle entraîné et sauvegardé sous : agroscan_model.h5")

# ============================================
# 5️⃣ VISUALISATION DES PERFORMANCES
# ============================================

plt.figure(figsize=(10, 4))

# Précision
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.title('Évolution de la précision')
plt.xlabel('Épochs')
plt.ylabel('Accuracy')
plt.legend()

# Perte
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Validation')
plt.title('Évolution de la perte')
plt.xlabel('Épochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.show()
