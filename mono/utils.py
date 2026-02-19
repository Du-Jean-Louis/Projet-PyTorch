# Fonctions d'entraînement de modèle
import torch 
from torch import nn
from pathlib import Path

def train_step_classification(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               device = "cpu"):
    """Réalise une étape d'entraînement pour un problème de classification"""
    model.train()

    # Métriques globales
    train_loss, train_acc = 0, 0

    # Boucle sur les batchs
    for (X, y) in dataloader:
        # Envoie les données sur le bon device
        X, y = X.to(device), y.to(device)

        # 1. Prédiction avec le modèle
        y_pred = model(X)

        # 2. Calcul et cumul de la loss et de l'accuracy
        loss = loss_fn(y_pred, y)
        train_loss += loss.item() 
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)

        # 3. Reset le gradient à zéro
        optimizer.zero_grad()

        # 4. Rétropropagation
        loss.backward()

        # 5. Optimisation
        optimizer.step()

    # Moyennise l'accuracy et la loss sur le nombre de batch
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc

def test_step_classification(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device = "cpu"):
    """Réalise une étape de test pour un problème de classification"""
    # Passe le modèle en mode évaluation
    model.eval() 

    # Métriques globales
    test_loss, test_acc = 0, 0

    # Enlève les gradients
    with torch.inference_mode():
        # Boucle sur les batchs
        for batch, (X, y) in enumerate(dataloader):
            # Envoie les données sur le bon device
            X, y = X.to(device), y.to(device)

            # 1. Prédiction avec le modèle
            test_pred_logits = model(X)

            # 2. Calcul et cumul de la loss et de l'accuracy
            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()
            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

    # Moyennise l'accuracy et la loss sur le nombre de batch
    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc

def train_classification(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          test_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module = nn.CrossEntropyLoss(),
          epochs: int = 5,
          print_step: int = 1):
    """Entraîne le modèle de classification"""

    # 2. Crée un dictionnaire vide
    results = {"train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }

    # 3. Boucle sur le nombre d'epochs
    for epoch in range(epochs):
        train_loss, train_acc = train_step_classification(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer)
        test_loss, test_acc = test_step_classification(model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn)

        # 4. Impression des résultats
        if not epoch%print_step:
            print(
                f"Epoch: {epoch+1} | "
                f"train_loss: {train_loss:.4f} | "
                f"train_acc: {train_acc:.4f} | "
                f"test_loss: {test_loss:.4f} | "
                f"test_acc: {test_acc:.4f}"
            )

        # 5. Mise à jour du dictionnaire
        results["train_loss"].append(train_loss.item() if isinstance(train_loss, torch.Tensor) else train_loss)
        results["train_acc"].append(train_acc.item() if isinstance(train_acc, torch.Tensor) else train_acc)
        results["test_loss"].append(test_loss.item() if isinstance(test_loss, torch.Tensor) else test_loss)
        results["test_acc"].append(test_acc.item() if isinstance(test_acc, torch.Tensor) else test_acc)

    # 6. Renvoie le dictionnaire résultat
    return results

def save_model(model: torch.nn.Module, path: Path):
    """Enregistre un modèle dans un fichier .pth
    Entrées : 
    model : modèle à stocker
    path : Path auquel on veut stoker le fichier
    """
    if not (path.suffix == ".pth"):
        raise FileNotFoundError("Mauvaise extension de fichier")
    
    print(f"Enregistrement du modèle dans : {path}")
    torch.save(obj=model.state_dict(), f=path)

def load_model(model:torch.nn.Module, path: Path):
    """
    Charge un modèle pré-enregistré dans un fichier .pth
    Entrées :
    model : model dans lequel charger nos informations
    path : Path où est stocker le fichier
    """
    if not (path.suffix == ".pth"):
        raise FileNotFoundError("Mauvaise extension de fichier")
    
    model.load_state_dict(torch.load(f=path))