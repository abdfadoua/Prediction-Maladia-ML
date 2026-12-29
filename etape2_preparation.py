"""Étape 2 : nettoyage et préparation des données."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import ATTRIBUTS, MALADIES, charger_donnees

colonnes_X = list(ATTRIBUTS)   # les noms des attributs
colonnes_y = list(MALADIES)    # les noms des maladies

df = charger_donnees()
print("Nombre de lignes au départ :", len(df))

# ---------------------------------------------------------------
# 1. Suppression des doublons et des diagnostics manquants
# ---------------------------------------------------------------
df = df.drop_duplicates()
print("Après suppression des doublons :", len(df))

# Si on ne sait pas si le patient est malade, on ne peut rien apprendre de lui
df = df.dropna(subset=colonnes_y)
print("Après suppression des diagnostics manquants :", len(df))

# ---------------------------------------------------------------
# 2. Correction des valeurs
# ---------------------------------------------------------------
# IMC manquant : on le calcule avec le poids et la taille
imc_calcule = df["WeightInKilograms"] / df["HeightInMeters"] ** 2
df["BMI"] = df["BMI"].fillna(imc_calcule)

# IMC très élevé (rare) : on le limite à 60
df["BMI"] = df["BMI"].clip(upper=60)

# Moins de 3 h ou plus de 16 h de sommeil : sûrement une erreur, donc valeur manquante
df.loc[df["SleepHours"] < 3, "SleepHours"] = np.nan
df.loc[df["SleepHours"] > 16, "SleepHours"] = np.nan

# ---------------------------------------------------------------
# 3. Encodage : on transforme le texte en nombres
# ---------------------------------------------------------------
oui_non = {"Yes": 1, "No": 0}

# Chaque tranche d'âge est remplacée par son milieu
ages = {
    "Age 18 to 24": 21, "Age 25 to 29": 27, "Age 30 to 34": 32, "Age 35 to 39": 37,
    "Age 40 to 44": 42, "Age 45 to 49": 47, "Age 50 to 54": 52, "Age 55 to 59": 57,
    "Age 60 to 64": 62, "Age 65 to 69": 67, "Age 70 to 74": 72, "Age 75 to 79": 77,
    "Age 80 or older": 82,
}

# La santé générale a un ordre : de 1 (excellente) à 5 (mauvaise)
sante = {"Excellent": 1, "Very good": 2, "Good": 3, "Fair": 4, "Poor": 5}

# Tabac : deux colonnes 0/1. Une personne qui n'a jamais fumé a 0 dans les deux
fumeur_actuel = {
    "Never smoked": 0, "Former smoker": 0,
    "Current smoker - now smokes some days": 1, "Current smoker - now smokes every day": 1,
}
ancien_fumeur = {
    "Never smoked": 0, "Former smoker": 1,
    "Current smoker - now smokes some days": 0, "Current smoker - now smokes every day": 0,
}

# Vapotage : même principe que le tabac, avec deux colonnes 0/1
vapote_actuel = {
    "Never used e-cigarettes in my entire life": 0, "Not at all (right now)": 0,
    "Use them some days": 1, "Use them every day": 1,
}
ancien_vapoteur = {
    "Never used e-cigarettes in my entire life": 0, "Not at all (right now)": 1,
    "Use them some days": 0, "Use them every day": 0,
}

data = pd.DataFrame()
data["Age"] = df["AgeCategory"].map(ages)
data["Homme"] = df["Sex"].map({"Male": 1, "Female": 0})
data["IMC"] = df["BMI"]
data["FumeurActuel"] = df["SmokerStatus"].map(fumeur_actuel)
data["AncienFumeur"] = df["SmokerStatus"].map(ancien_fumeur)
data["VapoteActuel"] = df["ECigaretteUsage"].map(vapote_actuel)
data["AncienVapoteur"] = df["ECigaretteUsage"].map(ancien_vapoteur)
data["Alcool"] = df["AlcoholDrinkers"].map(oui_non)
data["ActivitePhysique"] = df["PhysicalActivities"].map(oui_non)
data["HeuresSommeil"] = df["SleepHours"]
data["SanteGenerale"] = df["GeneralHealth"].map(sante)
data["JoursMauvaiseSantePhysique"] = df["PhysicalHealthDays"]
data["JoursMauvaiseSanteMentale"] = df["MentalHealthDays"]
data["Depression"] = df["HadDepressiveDisorder"].map(oui_non)
data["DifficulteMarche"] = df["DifficultyWalking"].map(oui_non)
data["Arthrite"] = df["HadArthritis"].map(oui_non)
for maladie in colonnes_y:
    data[maladie] = df[maladie].astype(int)

print("\nValeurs manquantes :\n", data.isnull().sum())

# ---------------------------------------------------------------
# 4. Séparation : 80 % pour l'entraînement, 20 % pour le test
# ---------------------------------------------------------------
# On colle les 4 maladies en un texte, par exemple "0100" = diabète seulement.
# stratify garde la même proportion de chaque groupe dans train et dans test.
groupes = (data["MaladieCardiaque"].astype(str) + data["Diabete"].astype(str)
           + data["BPCO"].astype(str) + data["AVC"].astype(str))
train, test = train_test_split(data, test_size=0.2, random_state=42, stratify=groupes)

# ---------------------------------------------------------------
# 5. Valeurs manquantes : on les remplace par la médiane
#    La médiane est calculée sur train seulement : le test doit rester « inconnu ».
# ---------------------------------------------------------------
medianes = train[colonnes_X].median()
train = train.fillna(medianes)
test = test.fillna(medianes)

print("\nTrain :", train.shape, " Test :", test.shape)
print("\nPart de malades dans train (%) :\n", (train[colonnes_y].mean() * 100).round(2))
print("\nPart de malades dans test (%) :\n", (test[colonnes_y].mean() * 100).round(2))

train.to_csv("donnees/train.csv", index=False)
test.to_csv("donnees/test.csv", index=False)

# ---------------------------------------------------------------
# 6. Matrice de corrélation
# ---------------------------------------------------------------
correlation = train.corr()
plt.figure(figsize=(12, 9))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1)
plt.title("Matrice de corrélation")
plt.savefig("figures/3_correlation.png", dpi=200, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 7. PCA : on résume les 12 colonnes en 2 axes pour dessiner les patients
# ---------------------------------------------------------------
scaler = StandardScaler()
X_normalise = scaler.fit_transform(train[colonnes_X])

pca = PCA(n_components=2)
points = pca.fit_transform(X_normalise)
variance = pca.explained_variance_ratio_ * 100
print("\nPart de l'information gardée par chaque axe (%) :", variance.round(1))

# 1 si le patient a au moins une des 4 maladies, sinon 0
malade = train[colonnes_y].max(axis=1)

plt.figure(figsize=(7, 5))
plt.scatter(points[:, 0], points[:, 1], c=malade, cmap="coolwarm", s=3, alpha=0.4)
plt.xlabel(f"Axe 1 ({variance[0]:.0f} % de l'information)")
plt.ylabel(f"Axe 2 ({variance[1]:.0f} % de l'information)")
plt.title("PCA (rouge = au moins une maladie, bleu = aucune)")
plt.savefig("figures/4_pca.png", dpi=200, bbox_inches="tight")
plt.close()
