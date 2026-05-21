"""
2026_05_13

Evaluation file: loads the second model and evaluates it on the test dataset.

Convolutional Neural Network (CNN) exercise for the
Programmazione avanzata ed intelligenza artificiale [146179]
class at the University of Trento.

Objective: Application of a CNN in a toy example — Model 2 comparison
"""
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from progetto.model2 import Model2
from progetto.inizializzazione_dataset import BlurDataloader, preprocess_data


### 1. Load Test Data
# get paths
base_path = Path(__file__).resolve().parent  # project folder path
dataset_filepath = base_path / "dataset"

# load data
blur_dataloader = BlurDataloader(dataset_filepath)
_, _, (x_test, y_test) = blur_dataloader.load_data()

# 2. Preprocess
# preparo il dataset di test senza augmentation per valutare il modello "pulito"
test_dataset = preprocess_data(x_test, y_test, training=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. Initialize Model and Load Saved Weights
# imposto device e carico il checkpoint impostando tutto per il dispositivo corretto 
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

# 4. Evaluation Loop
correct = 0
total = 0
all_preds = []
all_labels = []
with torch.no_grad():
    for images, labels in test_loader:
        # sposto batch su device per il calcolo
        images, labels = images.to(device), labels.to(device)

        # forward: ottengo i guess dal modello
        outputs = model(images)

        # dal guess ricavo le classi predette
        _, predicted = torch.max(outputs.data, 1)

        # aggiorno conteggi per accuracy
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # salvo predizioni e label per metriche post-hoc
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# Print same metrics as evaluate.py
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

### Extra: confusion matrix
# Compute confusion matrix from collected predictions and labels
cm = confusion_matrix(all_labels, all_preds)

# Plot confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Focus", "Blurred"])
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title(f'Confusion Matrix: Model2 (ResNet18) on Blur dataset\nAccuracy: {100 * correct / total:.2f}%')
plt.show()
accuracy = 100 * correct / total
print(f'Test Accuracy: {accuracy:.2f}%')
