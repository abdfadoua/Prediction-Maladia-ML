# Prédiction de maladies à partir de données patients

L'application estime la probabilité de quatre maladies (maladie cardiaque, diabète, BPCO, AVC)
à partir de 11 informations simples sur un patient. Projet pédagogique : ne pas utiliser pour un vrai diagnostic.

## Lancer l'application

Il faut Python 3.11 ou plus récent. Dans un terminal, depuis ce dossier :

```
pip install -r requirements.txt
python app.py
```

Attendre quelques secondes, puis ouvrir http://localhost:5000 dans le navigateur. Le modèle est déjà entraîné.
Pour arrêter l'application : Ctrl+C dans le terminal.

## Refaire tout le projet

```
python etape1_analyse.py         # statistiques, choix des attributs
python etape2_preparation.py     # nettoyage, encodage, corrélation, PCA
python etape3_modelisation.py    # entraînement et comparaison (3 à 10 minutes selon le PC)
python etape4_verification.py    # marges d'erreur, résultats par âge et par sexe
```

Si un message `InconsistentVersionWarning` apparaît, relancer l'étape 3 : le modèle sera recréé avec votre version.

## Contenu

| Élément | Rôle |
|---|---|
| `config.py` | Réglages communs : maladies, attributs, chargement des données |
| `etape0_echantillon.py` | Montre comment l'échantillon a été tiré (facultatif) |
| `etape1` à `etape4` | Les étapes du projet, dans l'ordre |
| `app.py` | L'application Flask : lit les réponses, calcule les probabilités, affiche les pages |
| `questions.py` | Le texte des 11 questions et les profils d'exemple |
| `templates/` | Les pages HTML |
| `static/` | Le style (`style.css`) et le questionnaire interactif (`questionnaire.js`) |
| `donnees/` | Échantillon brut (40 000 patients), puis `train.csv` et `test.csv` propres |
| `modele/`, `resultats/`, `figures/` | Modèle final, tableaux et graphiques produits |
| `rapport/` | Rapport technique et préparation de l'oral (LaTeX et PDF) |

## Données

[Indicators of Heart Disease (2022 UPDATE)](https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease),
fichier `heart_2022_with_nans.csv` (domaine public, CC0), tiré de l'enquête BRFSS 2022 des CDC.
