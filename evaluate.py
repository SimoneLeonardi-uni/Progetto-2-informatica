
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from progetto.model1 import Model1
from progetto.inizializzazione_dataset import BlurDataloader, preprocess_data


### 1. Load Test Data
# get paths
base_path = Path(__file__).resolve().parent  # project folder path
dataset_filepath = base_path / "dataset"

#  load data
blur_dataloader = BlurDataloader(dataset_filepath)
_, _, (x_test, y_test) = blur_dataloader.load_data()

# 2. Preprocess
# preparo il dataset di test senza augmentation per valutare il modello "pulito"
test_dataset = preprocess_data(x_test, y_test, training=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. Initialize Model and Load Saved Weights
# imposto device e carico il checkpoint impostando tutto per il dispositivo corretto 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Model1(pretrained=False).to(device)
model_filepath = base_path / "model1_blur.pth"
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
        # sposto batch su GPU/CPU per calcoli più veloci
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

print(f"Accuracy on test images: {100 * correct / total:.2f}%")

# Compute precision, recall and F1-score (binary classification)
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
plt.title(f'Confusion Matrix: Model1 (EfficientNet-B0) on Blur dataset\nAccuracy: {100 * correct / total:.2f}%')
plt.show()
