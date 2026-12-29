"""Étape 0 (facultative) : créer l'échantillon de travail à partir du fichier complet de Kaggle.

L'échantillon est déjà fourni dans donnees/donnees_sante.csv : ce script montre
seulement comment il a été obtenu. Pour le relancer, télécharger sur Kaggle
heart_2022_with_nans.csv et le placer dans le dossier donnees/.
"""
import pandas as pd

complet = pd.read_csv("donnees/heart_2022_with_nans.csv")
print("Fichier complet :", complet.shape)

# Tirage au hasard de 40 000 patients : assez pour apprendre, assez léger pour un PC portable
echantillon = complet.sample(n=40_000, random_state=42)
echantillon.to_csv("donnees/donnees_sante.csv", index=False)

# Vérification : l'échantillon ressemble-t-il au fichier complet ?
for colonne in ["HadHeartAttack", "HadAngina", "HadDiabetes", "HadCOPD", "HadStroke"]:
    print(f"{colonne:15s} complet {(complet[colonne] == 'Yes').mean():.2%}"
          f"   échantillon {(echantillon[colonne] == 'Yes').mean():.2%}")
