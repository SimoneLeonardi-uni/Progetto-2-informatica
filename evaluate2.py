"""
2026_05_13

File di valutazione: carica il secondo modello e lo valuta sul dataset di test.

Esercizio di Reti Neurali Convoluzionali (CNN) per il corso
Programmazione avanzata ed intelligenza artificiale [146179]
dell'Università di Trento.

Obiettivo: applicazione di una CNN in un esempio didattico — confronto Modello 2
"""
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

try:
    from progetto.dataaugmentation import BlurDataloader, preprocess_data
    from progetto.model2 import Model2
except ModuleNotFoundError:
    from dataaugmentation import BlurDataloader, preprocess_data
    from model2 import Model2


### 1. Carica i dati di test
# ottengo i percorsi
base_path = Path(__file__).resolve().parent  # percorso della cartella del progetto
dataset_filepath = base_path / "dataset"

# carico i dati
blur_dataloader = BlurDataloader(dataset_filepath)
_, _, (x_test, y_test) = blur_dataloader.load_data()

### 2. Pre-elaborazione
# preparo il dataset di test senza augmentation per valutare il modello "pulito"
test_dataset = preprocess_data(x_test, y_test, training=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

### 3. Inizializza modello e carica i pesi salvati
# imposto il device e carico il checkpoint sul dispositivo corretto
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Model2(pretrained=False).to(device)

model_filepath = base_path / "model2_blur.pth"
if not model_filepath.exists():
    raise FileNotFoundError(
        f"No Model2 checkpoint found at {model_filepath}. Run train2.py first to generate model2_blur.pth."
    )

# carico lo state dict sul device per evitare mismatch CPU/GPU
state = torch.load(model_filepath, map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()

# 4. Ciclo di valutazione
correct = 0
total = 0
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in test_loader:
        # sposto il batch sul device per il calcolo
        images, labels = images.to(device), labels.to(device)

        # forward: ottengo le predizioni grezze (logits) dal modello
        outputs = model(images)

        # dalle predizioni ricavo le classi predette
        _, predicted = torch.max(outputs.data, 1)

        # aggiorno i conteggi per calcolare l'accuracy
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # salvo predizioni e label per calcolare metriche post-hoc
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Stampo le stesse metriche di evaluate.py
print(f"Accuracy on test images: {100 * correct / total:.2f}%")

precision, recall, f1, _ = precision_recall_fscore_support(
    all_labels,
    all_preds,
    average="binary",
    zero_division=0,
)

print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1-score: {f1:.2f}")
# average='binary' perché qui siamo in classificazione binaria (sharp vs blurred)

### Extra: matrice di confusione
# calcolo la matrice di confusione dalle predizioni e dalle label raccolte
cm = confusion_matrix(all_labels, all_preds)

# visualizzo la matrice di confusione
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Focus", "Blurred"])
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title(f'Matrice di confusione: Model2 (ResNet18) sul dataset Blur\nAccuracy: {100 * correct / total:.2f}%')
plt.show()
accuracy = 100 * correct / total
print(f'Test Accuracy: {accuracy:.2f}%')
