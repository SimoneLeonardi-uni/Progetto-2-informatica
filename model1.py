import torch.nn as nn
import torchvision.models as models


class Model1(nn.Module):
    # Modello di classificazione binaria basato su EfficientNet-B0.
    def __init__(self, pretrained=True):
        # Inizializza la classe base di PyTorch (nn.Module).
        super(Model1, self).__init__()

        if pretrained:
            # parto da pesi ImageNet per far convergere più velocemente su poche epoche
            self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        else:
            # rete inizializzata da zero per vedere l'effetto del fine-tuning completo
            self.model = models.efficientnet_b0(weights=None)


        # Dropout p=0.5 per evitare overfitting: non facciamo dipendere la rete da pochi neuroni
        num_features = self.model.classifier[1].in_features 
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 2)
        )

    def forward(self, x):
        # Esegue il passaggio in avanti: prende un batch di immagini x
        # e restituisce i logits per le 2 classi.
        return self.model(x)