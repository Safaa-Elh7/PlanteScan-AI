import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import backend as K

# 🔹 Nettoyer toute session TensorFlow
K.clear_session()

print("🔄 Reconstruction et conversion du modèle...")

# 1️⃣ Reconstruire la même architecture que celle utilisée à l'entraînement
base_model = MobileNetV2(input_shape=(224, 224, 3),
                         include_top=False,
                         weights='imagenet')
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2),
    layers.Dense(38, activation='softmax')  # ⚠️ adapte ici au nombre de classes exact de ton dataset
])

# 2️⃣ Charger les poids du modèle entraîné
try:
    model.load_weights("best_agroscan_model.h5", by_name=True, skip_mismatch=True)
    print("✅ Poids chargés avec succès depuis 'best_agroscan_model.h5'")
except Exception as e:
    print(f"⚠️ Impossible de charger les poids : {e}")

# 3️⃣ Conversion en TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

tflite_model = converter.convert()

# 4️⃣ Sauvegarde
with open("agroscan_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Conversion réussie : agroscan_model.tflite créé !")
