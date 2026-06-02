import torch.nn as nn
import torchvision.models as models


class Model2(nn.Module):
    # Modello di classificazione binaria basato su ResNet18.
    def __init__(self, pretrained: bool = True):
        # Inizializza la classe base di PyTorch (nn.Module).
        super(Model2, self).__init__()

        # parto da pesi ImageNet per far convergere più velocemente su poche epoche
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.model = models.resnet18(weights=weights)

        # Dropout p=0.5 per evitare overfitting: non facciamo dipendere la rete da pochi neuroni
        num_features = self.model.fc.in_features  # 512
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 2)
        )

    def forward(self, x):
        # Esegue il passaggio in avanti: prende un batch di immagini x
        # e restituisce i logits per le 2 classi.
        return self.model(x)