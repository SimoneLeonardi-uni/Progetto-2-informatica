"""
2026_05_08

File di training: allena il modello sul dataset blur e salva i pesi in un file .pth.

Esercizio di Reti Neurali Convoluzionali (CNN) per il corso
Programmazione avanzata ed intelligenza artificiale [146179]
dell'Università di Trento.

Obiettivo: applicazione di una CNN in un esempio didattico
"""
from pathlib import Path
import sys
from time import time

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
import numpy as np

from progetto.model2 import Model2  # second model is defined here
from progetto.inizializzazione_dataset import BlurDataloader, preprocess_data  # dataset is defined here
from progetto.dataaugmentation import get_augmentation_transform
# importo la pipeline di augmentation per chiarezza (usata indirettamente da preprocess_data)

aug_answer = input("Enable data augmentation? (y/n): ").strip().lower()
# chiedo se vogliamo augmentation
use_augmentation = aug_answer == 'y'

pretrained_answer = input("Use pretrained weights (ImageNet)? (y/n): ").strip().lower()
# chiediamo se partire da pesi ImageNet per migliorare la convergenza iniziale
use_pretrained = pretrained_answer == 'y'

### step 1 - carica il dataset blur

# ottengo i percorsi
base_path = Path(__file__).resolve().parent  # percorso della cartella del progetto
dataset_filepath = base_path / "dataset"

# carico i dati
blur_dataloader = BlurDataloader(dataset_filepath)
(x_train, y_train), (x_val, y_val), (x_test, y_test) = blur_dataloader.load_data()

### Preparazione dei DataLoader
train_dataset = preprocess_data(x_train, y_train, training=True, augmentation=use_augmentation)
val_dataset = preprocess_data(x_val, y_val, training=False, augmentation=False)
test_dataset = preprocess_data(x_test, y_test, training=False, augmentation=False)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
# Shuffle migliora la generalizzazione mescolando gli esempi
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

### step 2 - train model

# bilancio delle classi: peso inverso alla frequenza per evitare bias verso la classe dominante
y_train_np = np.array(y_train)
class_counts = np.bincount(y_train_np)
total_samples = len(y_train_np)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class_weights = torch.tensor([total_samples / (len(class_counts) * count) for count in class_counts], dtype=torch.float32).to(device)
# Dataset sbilanciato: CrossEntropy pesata per penalizzare la classe minoritaria

print(f"Class distribution in training set:")
print(f"  Sharp (0): {class_counts[0]} images ({100*class_counts[0]/total_samples:.1f}%)")
print(f"  Blurred (1): {class_counts[1]} images ({100*class_counts[1]/total_samples:.1f}%)")
print(f"Class weights: {class_weights.cpu().numpy()}\n")

### Definizione delle impostazioni di training
# inizializzo modello, loss e ottimizzatore; lo scheduler regola il learning rate se la validation loss non migliora
model = Model2(pretrained=use_pretrained).to(device)
loss_function = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=0.0001)
# Riduciamo il learning rate quando la validation loss si blocca per aggiustamenti più fini
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-6)

epochs = 200
print(f"Training on {device}...")
print(f"Epochs: {epochs}\n")

# conto il tempo totale di training per ogni run in modo da reportarlo
training_start_time = time()
best_val_loss = float("inf")
best_model_state = None
early_stopping_patience = 20
early_stopping_counter = 0

### training loop
for epoch in range(epochs):
    epoch_start_time = time()
    model.train() # imposto il modello in modalità train così dropout/bn si comportano correttamente
    epoch_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # sposto il batch sul device scelto per velocizzare

        ## Passaggio forward: ottengo logits e calcolo la loss per il batch corrente
        outputs = model(images)
        loss = loss_function(outputs, labels)

        ## Passaggio backward: calcolo i gradienti e aggiorno i pesi con Adam
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    model.eval()
    val_loss_sum = 0.0
    first_batch_printed = False
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            # diagnostica: stampo logits/probabilità per controllare la distribuzione iniziale
            if epoch == 0 and not first_batch_printed:
                probs = torch.softmax(outputs, dim=1)
                print(f"\n[DIAGNOSTIC - EPOCH {epoch+1}, FIRST VAL BATCH]")
                print(f"{'Sample':<8} {'Logit_0':<10} {'Logit_1':<10} {'Prob_0':<10} {'Prob_1':<10} {'True_Label':<12} {'Pred':<8}")
                print("-" * 80)
                for i in range(min(8, len(outputs))):
                    pred_label = torch.argmax(probs[i]).item()
                    print(f"{i:<8} {outputs[i, 0].item():<10.4f} {outputs[i, 1].item():<10.4f} {probs[i, 0].item():<10.4f} {probs[i, 1].item():<10.4f} {labels[i].item():<12} {pred_label:<8}")
                first_batch_printed = True
            
            loss = loss_function(outputs, labels)
            val_loss_sum += loss.item()

    avg_val_loss = val_loss_sum / len(val_loader)

    epoch_end_time = time()
    epoch_time = epoch_end_time - epoch_start_time
    print(f"Epoch [{epoch+1}/{epochs}],\tLoss: {epoch_loss/len(train_loader):.4f} \t Val Loss: {avg_val_loss:.4f} \t elapsed time: {epoch_time:.4f} seconds")

    # aggiorno stato migliore se la validation loss migliora, altrimenti conto le epoche senza miglioramento
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        best_model_state = model.state_dict()
        early_stopping_counter = 0
    else:
        early_stopping_counter += 1

    # faccio avanzare lo scheduler basato sulla val loss
    scheduler.step(avg_val_loss)

    # Early stopping: fermo il training se la validation loss non migliora (evitiamo overfitting)
    if early_stopping_counter >= early_stopping_patience:
        print(f"Early stopping at epoch {epoch+1}")
        break

training_end_time = time()
training_time = training_end_time - training_start_time
print(f"Training completed in {training_time:.4f} seconds")

### step 3 - salvataggio dei pesi (state dict)
model_filepath = base_path / "model2_blur.pth"
if best_model_state is not None:
    # salvo lo stato del modello con la migliore val loss per riproducibilità
    torch.save(best_model_state, model_filepath)
else:
    torch.save(model.state_dict(), model_filepath)
print(f"Model saved to {model_filepath}")