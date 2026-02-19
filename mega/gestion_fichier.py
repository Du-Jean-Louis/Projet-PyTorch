# Ce sont des fonctions pour gérer la création des dossiers et la gestion des fichiers

from pathlib import Path

def walk_through_dir(p: Path):
    """Fonction qui affiche un aperçu des différents dossiers et sous-dossiers
    Entrée :
    p : un Path de pathlib représentant l'adresse relative ou absolue d'un dossier
    """
    try :
        for dirpath, dirnames, filenames in Path.walk(p):
            print(f"Il y a {len(dirnames)} sous-dossier(s) et {len(filenames)} fichier(s) dans le dossier '{dirpath}'.")
    except :
        raise TypeError(f"{p} n'est pas un Path")

def create_folders(folders, current_folder="."):
    """Crée les dossiers et sous-dossiers demandés 
    folders est une liste de listes de str décrites de cette manière :
    [['Folder1','Folder2','Folder3'],['SubFolder1','SubFolder2'],...] -> Permettra de créer toutes les combinaisons de chemin possible
    """
    next_folders = folders[0]

    for folder in next_folders:
        new_folder = Path(current_folder) / folder
        new_folder.mkdir(exist_ok=True)

        if (len(folders)>1):
            create_folders(folders=folders[1:],current_folder=new_folder)

def clean_folder(top : Path):
    """
    Supprime tous ce qu'il y a dans le dossier au Path indiqué
    Entrée : 
    top : Path du dossier à nettoyer
    """
    for root, dirs, files in top.walk(top_down=False):
        for name in files:
            (root / name).unlink()
        for name in dirs:
            (root / name).rmdir()