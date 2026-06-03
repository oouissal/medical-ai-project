import os

dataset_path = r"C:\Users\OUISSAL\Desktop\s8\IA\Medical_Project\dataset"

# supprimer fichiers inutiles
def clean_dataset(folder):
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.startswith("._") or file == ".DS_Store":
                file_path = os.path.join(root, file)
                try:
                    os.remove(file_path)
                    print("Supprimé:", file_path)
                except:
                    pass

clean_dataset(dataset_path)

print("terminé")