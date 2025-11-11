import kagglehub

# Téléchargement de la dernière version du dataset Plant Disease Detection
path = kagglehub.dataset_download("karagwaanntreasure/plant-disease-detection")

print("✅ Dataset téléchargé ici :", path)
