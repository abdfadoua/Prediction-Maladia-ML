"""Étape 4 : le modèle final est-il fiable, et l'est-il pour tout le monde ?"""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import ATTRIBUTS, MALADIES

test = pd.read_csv("donnees/test.csv")
X_test = test[list(ATTRIBUTS)]
final = joblib.load("modele/modele_final.joblib")

# ---------------------------------------------------------------
# 1. Marge d'erreur (méthode du bootstrap)
#    On tire 500 fois des patients au hasard dans le test et on recalcule les scores.
#    95 % des scores obtenus sont entre le minimum et le maximum affichés.
# ---------------------------------------------------------------
hasard = np.random.default_rng(42)
alertes = {}
marges = []

for maladie, nom in MALADIES.items():
    y = test[maladie].to_numpy()
    probas = final["modeles"][maladie].predict_proba(X_test)[:, 1]
    alerte = probas >= final["seuils"][maladie]   # True si le modèle donne l'alerte
    alertes[maladie] = alerte

    liste_auc = []
    liste_sensibilite = []
    for i in range(500):
        tirage = hasard.integers(0, len(y), len(y))   # numéros de patients tirés au hasard
        y_tire = y[tirage]
        alerte_tiree = alerte[tirage]
        liste_auc.append(roc_auc_score(y_tire, probas[tirage]))
        liste_sensibilite.append(alerte_tiree[y_tire == 1].mean())   # part de malades détectés

    marges.append({
        "Maladie": nom,
        "AUC min": np.percentile(liste_auc, 2.5),
        "AUC max": np.percentile(liste_auc, 97.5),
        "Sensibilité min": np.percentile(liste_sensibilite, 2.5),
        "Sensibilité max": np.percentile(liste_sensibilite, 97.5),
        "Fiabilité si pas d'alerte": 1 - y[alerte == False].mean(),
    })

marges = pd.DataFrame(marges).round(3)
marges.to_csv("resultats/marges_erreur.csv", index=False)
print("Marges d'erreur à 95 % :\n", marges.to_string())

# ---------------------------------------------------------------
# 2. Part de malades détectés selon l'âge et le sexe
# ---------------------------------------------------------------
groupes = {
    "Moins de 50 ans": test["Age"] < 50,
    "50 à 64 ans": (test["Age"] >= 50) & (test["Age"] < 65),
    "65 ans et plus": test["Age"] >= 65,
    "Femmes": test["Homme"] == 0,
    "Hommes": test["Homme"] == 1,
}

tableau = pd.DataFrame()
for groupe, dans_le_groupe in groupes.items():
    for maladie, nom in MALADIES.items():
        malades_du_groupe = dans_le_groupe & (test[maladie] == 1)
        tableau.loc[groupe, nom] = round(alertes[maladie][malades_du_groupe].mean(), 3)
        tableau.loc[groupe, nom + " (nb malades)"] = malades_du_groupe.sum()

tableau.to_csv("resultats/sensibilite_par_groupe.csv")
print("\nSensibilité par groupe :\n", tableau.to_string())
