"""Étape 1 : analyse des données et choix des attributs."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats.contingency import association
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import ATTRIBUTS_BRUTS, MALADIES, charger_donnees

# ---------------------------------------------------------------
# 1. Chargement et exploration des données
# ---------------------------------------------------------------
df = charger_donnees()
print(df.head())
print("Taille (lignes, colonnes) :", df.shape)
df.info()
print("Nombre de doublons :", df.duplicated().sum())
print("\nStatistiques descriptives :\n", df.describe().round(2))
print("\nValeurs manquantes par colonne :\n", df.isnull().sum())

# ---------------------------------------------------------------
# 2. Distribution des classes : combien de malades ?
# ---------------------------------------------------------------
plt.figure(figsize=(13, 3.5))
position = 1
for maladie, nom in MALADIES.items():
    print("\n", df.groupby(maladie).size())
    pourcentage = df[maladie].mean() * 100   # moyenne d'une colonne 0/1 = part de malades

    plt.subplot(1, 4, position)
    sns.countplot(x=maladie, data=df)
    plt.title(f"{nom} : {pourcentage:.1f} % de malades")
    plt.xlabel("0 = non malade, 1 = malade")
    plt.ylabel("Nombre de patients")
    position = position + 1
plt.tight_layout()
plt.savefig("figures/1_distribution_classes.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# 3. Lien entre chaque attribut et chaque maladie : le V de Cramér
#    0 = aucun lien, 1 = lien parfait.
#    La corrélation classique ne marche que sur des nombres. Le V de Cramér
#    marche aussi sur du texte (exemple : « Never smoked »).
# ---------------------------------------------------------------
# On retire les colonnes des maladies : elles contiennent la réponse à prédire
colonnes_maladies = ["HadHeartAttack", "HadAngina", "HadDiabetes", "HadCOPD", "HadStroke"]
candidats = df.drop(columns=colonnes_maladies + list(MALADIES)).columns

liens = pd.DataFrame()
for maladie, nom in MALADIES.items():
    for colonne in candidats:
        valeurs = df[colonne]
        if pd.api.types.is_numeric_dtype(valeurs):
            valeurs = pd.qcut(valeurs, 5, duplicates="drop")   # nombres -> 5 tranches
        tableau = pd.crosstab(valeurs, df[maladie])            # nombre de patients par case
        liens.loc[colonne, nom] = association(tableau, method="cramer")

# On trie du lien le plus fort au lien le plus faible
ordre = liens.mean(axis=1).sort_values(ascending=False).index
liens = liens.loc[ordre]
liens.round(3).to_csv("resultats/liens_attributs_maladies.csv")
print("\nV de Cramér :\n", liens.round(2))

plt.figure(figsize=(7, 9.5))
sns.heatmap(liens, annot=True, cmap="Blues", fmt=".2f")
plt.title("Lien entre les attributs et les maladies")
plt.savefig("figures/2_liens_attributs_maladies.png", dpi=200, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 4. Est-ce que 11 attributs suffisent ?
#    On compare le score AUC avec tous les attributs, puis avec les 11 choisis.
# ---------------------------------------------------------------
def calculer_auc(colonnes, maladie):
    donnees = df.dropna(subset=[maladie])
    X = pd.get_dummies(donnees[colonnes], dummy_na=True)   # encodage one-hot du texte
    X = X.astype(float)
    X = X.fillna(X.median())
    y = donnees[maladie]
    modele = Pipeline([("normalisation", StandardScaler()),
                       ("modele", LogisticRegression(max_iter=1000))])
    scores = cross_val_score(modele, X, y, cv=3, scoring="roc_auc")
    return scores.mean()


comparaison = pd.DataFrame()
for maladie, nom in MALADIES.items():
    comparaison.loc[nom, "Tous les attributs"] = calculer_auc(candidats, maladie)
    comparaison.loc[nom, "Attributs retenus"] = calculer_auc(ATTRIBUTS_BRUTS, maladie)

comparaison.round(3).to_csv("resultats/selection_attributs.csv")
print("\nAUC selon les attributs utilisés :\n", comparaison.round(3))
