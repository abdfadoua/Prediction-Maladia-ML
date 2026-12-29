"""Étape 3 : entraînement, évaluation et comparaison des trois modèles.

Durée : 3 à 10 minutes selon le PC.

Organisation de ce fichier :
    1. Chargement des données préparées à l'étape 2
    2. Outils communs aux 3 modèles (seuil, fonction d'entraînement/évaluation)
    3. MODÈLE 1 : Régression logistique   (code séparé, commenté)
    4. MODÈLE 2 : k-NN                    (code séparé, commenté)
    5. MODÈLE 3 : Forêt aléatoire         (code séparé, commenté)
    6. Rassemblage des résultats et sauvegarde des CSV
    7. Choix du modèle final
    8. Graphiques (comparaison par maladie, comparaison globale, matrices de confusion,
       malades détectés vs ratés, calibration, coefficients)
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import ATTRIBUTS, MALADIES

# ---------------------------------------------------------------
# 1. Chargement des données préparées à l'étape 2
# ---------------------------------------------------------------
train = pd.read_csv("donnees/train.csv")
test = pd.read_csv("donnees/test.csv")
X_train = train[list(ATTRIBUTS)]
X_test = test[list(ATTRIBUTS)]

# Liste des 3 modèles, rangés du plus simple au plus complexe.
# (sert plus bas pour les graphiques et le choix du modèle final)
noms_modeles = ["Régression logistique", "k-NN", "Forêt aléatoire"]

# Validation croisée : train est coupé en 5 parties, chacune sert de test à son tour.
# Elle est utilisée par les 3 modèles, donc définie une seule fois ici.
validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ---------------------------------------------------------------
# 2. Outils communs aux 3 modèles
#    (la partie propre à CHAQUE modèle est plus bas, une section par modèle)
# ---------------------------------------------------------------

# Dictionnaires où l'on range les résultats. Exemple : modeles["AVC"]["k-NN"]
modeles = {maladie: {} for maladie in MALADIES}
seuils = {maladie: {} for maladie in MALADIES}
probas_test = {maladie: {} for maladie in MALADIES}
hyperparametres = []   # une ligne par (maladie, modèle) : quels hyperparamètres ont été choisis
metriques = []         # une ligne par (maladie, modèle, seuil) : les scores obtenus


def choisir_seuil(y, probas):
    """Renvoie le seuil de probabilité qui détecte 80 % des malades.

    Par défaut, un modèle classe « malade » à partir de 50 % de probabilité.
    Mais pour une maladie, on préfère souvent rater moins de malades, quitte
    à avoir plus de fausses alertes. On baisse donc le seuil.

    Méthode : on trie les probabilités des VRAIS malades de la plus grande à
    la plus petite, puis on prend celle qui se trouve à 80 % de la liste.
    Avec ce seuil, 80 % des malades du jeu d'entraînement auraient été détectés.
    """
    probas_malades = np.sort(probas[y == 1])[::-1]
    nombre_a_detecter = int(np.ceil(0.80 * len(probas_malades)))
    return probas_malades[nombre_a_detecter - 1]


def entrainer_et_evaluer(nom_modele, estimateur, grille, maladie, nom_maladie):
    """Entraîne UN modèle pour UNE maladie, puis l'évalue. Code commun aux 3 modèles.

    Ce que fait cette fonction, dans l'ordre :
      a) construire un Pipeline : normaliser les données puis appliquer le modèle
      b) essayer tous les hyperparamètres de la grille et garder les meilleurs (GridSearchCV)
      c) choisir un seuil de décision sur les données d'ENTRAÎNEMENT uniquement
      d) évaluer les performances sur les données de TEST, avec le seuil 0,5 et le seuil adapté
      e) ranger le modèle, le seuil et les probabilités prédites dans les dictionnaires globaux

    Seuls les arguments (estimateur, grille) changent d'un modèle à l'autre : c'est
    ce qui est défini séparément dans la section de chaque modèle plus bas.
    """
    y_train = train[maladie]
    y_test = test[maladie]
    print("Entraînement :", nom_maladie, "-", nom_modele)

    # a) Le Pipeline enchaîne deux étapes : normaliser les données, puis appliquer le modèle.
    #    La normalisation (StandardScaler) met tous les attributs à la même échelle
    #    (moyenne 0, écart-type 1), ce qui est important pour le k-NN et la régression logistique.
    pipeline = Pipeline([("normalisation", StandardScaler()),
                         ("modele", estimateur)])

    # b) GridSearchCV essaie chaque combinaison d'hyperparamètres de "grille",
    #    avec une validation croisée à 5 plis, et garde celle qui donne la meilleure AUC.
    #    « modele__xxx » veut dire : le paramètre xxx de l'étape « modele » du Pipeline.
    #    (n_jobs=-1 utilise tous les processeurs de l'ordinateur pour aller plus vite)
    grid_search = GridSearchCV(pipeline, grille, scoring="roc_auc", cv=validation, n_jobs=-1)
    grid_search.fit(X_train, y_train)
    modele = grid_search.best_estimator_
    print("   Meilleurs hyperparamètres :", grid_search.best_params_)
    print("   AUC en validation croisée :", round(grid_search.best_score_, 3))

    # On garde une trace lisible des hyperparamètres choisis (pour le CSV final)
    texte = str(grid_search.best_params_)
    for signe in ["modele__", "'", "{", "}"]:
        texte = texte.replace(signe, "")
    hyperparametres.append({
        "Maladie": nom_maladie,
        "Modèle": nom_modele,
        "AUC validation": grid_search.best_score_,
        "Écart-type": grid_search.cv_results_["std_test_score"][grid_search.best_index_],
        "Hyperparamètres": texte.replace(": ", "="),
    })

    # c) Choix du seuil sur les données d'entraînement (jamais sur le test, pour ne pas tricher).
    #    cross_val_predict refait une validation croisée et renvoie, pour chaque patient du
    #    train, la probabilité prédite par le modèle quand il n'a pas vu ce patient pendant
    #    l'entraînement. [:, 1] garde la 2e colonne : la probabilité d'être malade.
    probas_train = cross_val_predict(modele, X_train, y_train, cv=validation,
                                     method="predict_proba", n_jobs=-1)[:, 1]
    seuil = choisir_seuil(y_train, probas_train)

    # d) Évaluation sur le test, avec le seuil habituel (0,5) puis avec notre seuil adapté
    probas = modele.predict_proba(X_test)[:, 1]
    for nom_seuil, valeur_seuil in [("0,5", 0.5), ("adapté", seuil)]:
        y_pred = (probas >= valeur_seuil).astype(int)
        # vn = vrais négatifs, fp = faux positifs, fn = faux négatifs, vp = vrais positifs
        vn, fp, fn, vp = confusion_matrix(y_test, y_pred).ravel()
        metriques.append({
            "Maladie": nom_maladie,
            "Modèle": nom_modele,
            "Seuil": nom_seuil,
            "Valeur du seuil": valeur_seuil,
            "Exactitude": accuracy_score(y_test, y_pred),
            "Précision": precision_score(y_test, y_pred, zero_division=0),
            "Sensibilité": recall_score(y_test, y_pred),
            "Spécificité": vn / (vn + fp),
            "F1-score": f1_score(y_test, y_pred),
            "AUC": roc_auc_score(y_test, probas),
            "Brier": brier_score_loss(y_test, probas),
            "VP": vp, "FN": fn, "FP": fp, "VN": vn,
        })

    # e) On range tout pour pouvoir s'en servir plus tard (graphiques, modèle final, etc.)
    modeles[maladie][nom_modele] = modele
    seuils[maladie][nom_modele] = seuil
    probas_test[maladie][nom_modele] = probas


# =================================================================
# 3. MODÈLE 1 : RÉGRESSION LOGISTIQUE
# -----------------------------------------------------------------
# Principe : le modèle calcule une somme pondérée des attributs du patient
# (âge, tension, cholestérol, ...), chaque attribut ayant un coefficient.
# Cette somme est ensuite transformée en une probabilité entre 0 et 1 par
# une fonction en forme de « S » (fonction logistique).
#
# C'est le modèle le plus simple des trois, et le plus facile à expliquer :
# un coefficient positif pour un attribut veut dire qu'il AUGMENTE le risque,
# un coefficient négatif veut dire qu'il le DIMINUE (voir section 9, plus bas).
#
# Hyperparamètre réglé par GridSearchCV : C (force de régularisation)
#   - Un petit C (ex. 0.001) oblige le modèle à rester simple, avec des
#     coefficients proches de 0 : il généralise mieux mais peut être trop simple.
#   - Un grand C (ex. 10) laisse le modèle coller de plus près aux données
#     d'entraînement, au risque de sur-apprendre (moins bien généraliser).
# =================================================================
grille_logistique = {"modele__C": [0.001, 0.01, 0.1, 1, 10]}

for maladie, nom_maladie in MALADIES.items():
    estimateur_logistique = LogisticRegression(max_iter=1000)
    entrainer_et_evaluer("Régression logistique", estimateur_logistique,
                          grille_logistique, maladie, nom_maladie)


# =================================================================
# 4. MODÈLE 2 : k PLUS PROCHES VOISINS (k-NN)
# -----------------------------------------------------------------
# Principe : pour prédire si un nouveau patient est malade, le modèle ne
# calcule aucune formule. Il regarde simplement, parmi tous les patients
# connus (du train), les « k » patients qui lui ressemblent le plus (les
# plus proches selon leurs attributs), et prend la proportion de malades
# parmi ces k voisins comme probabilité.
#
# C'est un modèle « paresseux » : il n'apprend rien à l'avance, il compare
# à chaque nouvelle prédiction. C'est pour cela que la normalisation des
# données (StandardScaler, dans le Pipeline) est essentielle : sans elle,
# un attribut avec de grandes valeurs (ex. le cholestérol) écraserait les
# autres dans le calcul de distance.
#
# Hyperparamètre réglé par GridSearchCV : n_neighbors (le « k »)
#   - Un petit k (ex. 25) rend le modèle sensible aux cas particuliers,
#     parfois trop (il peut réagir au moindre bruit dans les données).
#   - Un grand k (ex. 300) lisse davantage les prédictions, au risque de
#     diluer l'information si on prend trop de voisins très différents.
# =================================================================
grille_knn = {"modele__n_neighbors": [25, 75, 150, 300]}

for maladie, nom_maladie in MALADIES.items():
    estimateur_knn = KNeighborsClassifier()
    entrainer_et_evaluer("k-NN", estimateur_knn, grille_knn, maladie, nom_maladie)


# =================================================================
# 5. MODÈLE 3 : FORÊT ALÉATOIRE (RANDOM FOREST)
# -----------------------------------------------------------------
# Principe : c'est un ensemble de nombreux arbres de décision (ici 200,
# n_estimators=200). Chaque arbre pose une suite de questions simples sur
# les attributs du patient (ex. « âge > 55 ? » puis « tension > 140 ? »...)
# pour arriver à une prédiction. Chaque arbre est entraîné sur un sous-
# ensemble légèrement différent des données (d'où le mot « aléatoire »).
# La prédiction finale est la moyenne des votes de tous les arbres, ce qui
# donne un modèle plus robuste qu'un seul arbre de décision.
#
# C'est le modèle le plus complexe des trois : il peut capturer des
# relations non linéaires entre les attributs, mais il est plus difficile
# à interpréter qu'une régression logistique.
#
# Hyperparamètres réglés par GridSearchCV :
#   - max_depth : la profondeur maximale de chaque arbre (nombre de
#     questions posées à la suite). None = pas de limite. Une grande
#     profondeur permet des règles plus fines mais risque de sur-apprendre.
#   - min_samples_leaf : le nombre minimum de patients exigé dans chaque
#     feuille finale de l'arbre. Plus cette valeur est grande, plus l'arbre
#     est simple et généralise mieux (il évite les feuilles avec 1 ou 2
#     patients, qui ne reflètent que des cas isolés).
# =================================================================
grille_foret = {"modele__max_depth": [6, 10, None], "modele__min_samples_leaf": [10, 50]}

for maladie, nom_maladie in MALADIES.items():
    estimateur_foret = RandomForestClassifier(n_estimators=200, random_state=42)
    entrainer_et_evaluer("Forêt aléatoire", estimateur_foret, grille_foret, maladie, nom_maladie)


# ---------------------------------------------------------------
# 6. Rassemblage des résultats des 3 modèles x 4 maladies = 12 modèles
# ---------------------------------------------------------------
hyperparametres = pd.DataFrame(hyperparametres)
metriques = pd.DataFrame(metriques)
hyperparametres.round(4).to_csv("resultats/hyperparametres.csv", index=False)
metriques.round(4).to_csv("resultats/metriques.csv", index=False)
print("\nRésultats sur le test :\n", metriques.round(3).to_string())

# ---------------------------------------------------------------
# 7. Choix du modèle final
#    Si deux modèles ont presque la même AUC (moins de 0,01 d'écart),
#    on garde le plus simple. noms_modeles est rangé du plus simple
#    au plus complexe (régression logistique < k-NN < forêt aléatoire).
# ---------------------------------------------------------------
auc_moyennes = hyperparametres.groupby("Modèle")["AUC validation"].mean()
print("\nAUC moyenne en validation croisée :\n", auc_moyennes.round(4))

for nom_modele in noms_modeles:
    if auc_moyennes[nom_modele] >= auc_moyennes.max() - 0.01:
        final = nom_modele
        break
print("\nModèle final :", final)

# On enregistre le modèle final pour l'application Flask
modele_final = {"nom": final, "modeles": {}, "seuils": {}, "frequences": {}}
for maladie in MALADIES:
    modele_final["modeles"][maladie] = modeles[maladie][final]
    modele_final["seuils"][maladie] = float(seuils[maladie][final])
    modele_final["frequences"][maladie] = float(train[maladie].mean())   # part de malades
joblib.dump(modele_final, "modele/modele_final.joblib")

# ---------------------------------------------------------------
# 8. Comparaison des 3 modèles, maladie par maladie (barres plutôt que courbes ROC)
#    Pour chaque maladie, on affiche 5 barres par modèle : Sensibilité, Spécificité,
#    Exactitude, F1-score et AUC, toutes calculées avec le seuil adapté.
#    Plus la barre est haute (proche de 1), meilleur est le modèle sur cette mesure.
# ---------------------------------------------------------------
mesures_affichees = ["Sensibilité", "Spécificité", "Exactitude", "F1-score", "AUC"]
resultats_adaptes_detail = metriques[metriques["Seuil"] == "adapté"]

plt.figure(figsize=(16, 4))
position = 1
largeur_barre = 0.25  # largeur d'une barre ; avec 3 modèles, 3 x 0,25 = 0,75 tient dans un emplacement
for maladie, nom_maladie in MALADIES.items():
    plt.subplot(1, 4, position)
    lignes_maladie = resultats_adaptes_detail[resultats_adaptes_detail["Maladie"] == nom_maladie]
    positions_x = np.arange(len(mesures_affichees))   # un emplacement par mesure (0, 1, 2, 3, 4)
    for i, nom_modele in enumerate(noms_modeles):
        ligne = lignes_maladie[lignes_maladie["Modèle"] == nom_modele]
        valeurs = ligne[mesures_affichees].values[0]
        # on décale chaque modèle d'une largeur de barre pour que les 3 soient côte à côte
        plt.bar(positions_x + (i - 1) * largeur_barre, valeurs, width=largeur_barre, label=nom_modele)
    plt.xticks(positions_x, mesures_affichees, rotation=30, ha="right", fontsize=8)
    plt.ylim(0, 1)
    plt.title(nom_maladie)
    plt.legend(fontsize=7)
    position = position + 1
plt.tight_layout()
plt.savefig("figures/5_comparaison_par_maladie.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# 9. Comparaison des trois modèles (moyenne des 4 maladies, avec notre seuil)
# ---------------------------------------------------------------
resultats_adaptes = metriques[metriques["Seuil"] == "adapté"]
colonnes = ["AUC", "Sensibilité", "Spécificité", "Exactitude", "F1-score", "Précision"]
moyennes = resultats_adaptes.groupby("Modèle")[colonnes].mean()
moyennes.round(4).to_csv("resultats/comparaison_moyenne.csv")
print("\nMoyenne des 4 maladies :\n", moyennes.round(3))

moyennes.T.plot(kind="bar", figsize=(10, 4), rot=0)
plt.title("Comparaison des modèles")
plt.ylabel("Moyenne des 4 maladies")
plt.ylim(0, 1)
plt.savefig("figures/6_comparaison_modeles.png", dpi=200, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# 10. Matrices de confusion du modèle final
# ---------------------------------------------------------------
plt.figure(figsize=(15, 3.5))
position = 1
for maladie, nom_maladie in MALADIES.items():
    y_pred = probas_test[maladie][final] >= seuils[maladie][final]
    matrice = confusion_matrix(test[maladie], y_pred)
    plt.subplot(1, 4, position)
    sns.heatmap(matrice, annot=True, cmap="Blues", fmt="d", cbar=False,
                xticklabels=["Non malade", "Malade"], yticklabels=["Non malade", "Malade"])
    plt.title(nom_maladie)
    plt.xlabel("Prédiction")
    plt.ylabel("Réalité")
    position = position + 1
plt.tight_layout()
plt.savefig("figures/7_matrices_confusion.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# 11. Malades détectés vs ratés, par modèle (version "nombre de patients" du F1-score)
#     Pour chaque maladie, on prend les vrais malades du jeu de test (VP + FN, toujours
#     le même total quel que soit le modèle) et on regarde comment chaque modèle les
#     répartit : VP = malades détectés (barre verte), FN = malades ratés (barre rouge).
#     Plus la partie verte est grande, mieux le modèle détecte les malades.
# ---------------------------------------------------------------
plt.figure(figsize=(16, 4))
position = 1
positions_x = np.arange(len(noms_modeles))   # un emplacement par modèle (0, 1, 2)
for maladie, nom_maladie in MALADIES.items():
    plt.subplot(1, 4, position)
    lignes_maladie = resultats_adaptes_detail[resultats_adaptes_detail["Maladie"] == nom_maladie]
    detectes = [lignes_maladie[lignes_maladie["Modèle"] == m]["VP"].values[0] for m in noms_modeles]
    rates = [lignes_maladie[lignes_maladie["Modèle"] == m]["FN"].values[0] for m in noms_modeles]

    # barre empilée : la partie verte (détectés) puis, au-dessus, la partie rouge (ratés)
    plt.bar(positions_x, detectes, color="seagreen", label="Détectés")
    plt.bar(positions_x, rates, bottom=detectes, color="indianred", label="Ratés")

    # on écrit le nombre de patients au centre de chaque partie, pour lire les chiffres exacts
    for x, nb_detectes, nb_rates in zip(positions_x, detectes, rates):
        plt.text(x, nb_detectes / 2, str(nb_detectes), ha="center", va="center", color="white", fontsize=8)
        plt.text(x, nb_detectes + nb_rates / 2, str(nb_rates), ha="center", va="center", color="white", fontsize=8)

    plt.xticks(positions_x, noms_modeles, rotation=15, fontsize=8)
    plt.title(nom_maladie)
    plt.ylabel("Nombre de malades (jeu de test)")
    if position == 1:
        plt.legend(fontsize=8)
    position = position + 1
plt.tight_layout()
plt.savefig("figures/7bis_malades_detectes_rates.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# 12. Calibration : quand le modèle annonce 20 %, y a-t-il vraiment 20 % de malades ?
#     Si oui, les points sont proches de la ligne grise.
# ---------------------------------------------------------------
plt.figure(figsize=(15, 4))
position = 1
for maladie, nom_maladie in MALADIES.items():
    part_reelle, proba_annoncee = calibration_curve(test[maladie], probas_test[maladie][final],
                                                    n_bins=10, strategy="quantile")
    maximum = max(part_reelle.max(), proba_annoncee.max())
    plt.subplot(1, 4, position)
    plt.plot([0, maximum], [0, maximum], "--", color="gray")
    plt.plot(proba_annoncee, part_reelle, marker="o")
    plt.title(nom_maladie)
    plt.xlabel("Probabilité annoncée")
    plt.ylabel("Part réelle de malades")
    position = position + 1
plt.tight_layout()
plt.savefig("figures/8_calibration.png", dpi=200)
plt.close()

# ---------------------------------------------------------------
# 13. Influence des attributs : les coefficients de la régression logistique
#     Positif = augmente la probabilité, négatif = la diminue
#     (uniquement interprétable pour la régression logistique, pas pour les 2 autres modèles)
# ---------------------------------------------------------------
coefficients = pd.DataFrame(index=ATTRIBUTS.values())
for maladie, nom_maladie in MALADIES.items():
    regression = modeles[maladie]["Régression logistique"]["modele"]
    coefficients[nom_maladie] = regression.coef_[0]
coefficients.round(3).to_csv("resultats/coefficients.csv")
print("\nCoefficients :\n", coefficients.round(2))

plt.figure(figsize=(8, 5))
sns.heatmap(coefficients, annot=True, cmap="coolwarm", fmt=".2f", center=0)
plt.title("Influence des attributs (rouge = augmente, bleu = diminue)")
plt.savefig("figures/9_influence_attributs.png", dpi=200, bbox_inches="tight")
plt.close()
