"""Réglages communs à toutes les étapes : maladies, attributs et chargement des données."""
import numpy as np
import pandas as pd

# Les 4 maladies à prédire : nom de la colonne -> nom affiché
MALADIES = {
    "MaladieCardiaque": "Maladie cardiaque",
    "Diabete": "Diabète",
    "BPCO": "BPCO",
    "AVC": "AVC",
}

# Les 14 attributs choisis dans le fichier d'origine
ATTRIBUTS_BRUTS = [
    "AgeCategory", "Sex", "BMI", "SmokerStatus", "ECigaretteUsage", "AlcoholDrinkers",
    "PhysicalActivities", "SleepHours", "GeneralHealth",
    "PhysicalHealthDays", "MentalHealthDays", "HadDepressiveDisorder",
    "DifficultyWalking", "HadArthritis",
]

# Les mêmes attributs après l'encodage en nombres (le tabac et le vapotage donnent chacun 2 colonnes)
ATTRIBUTS = {
    "Age": "Âge",
    "Homme": "Sexe masculin",
    "IMC": "IMC",
    "FumeurActuel": "Fumeur actuel",
    "AncienFumeur": "Ancien fumeur",
    "VapoteActuel": "Vapote actuellement",
    "AncienVapoteur": "Ancien vapoteur",
    "Alcool": "Alcool (30 derniers jours)",
    "ActivitePhysique": "Activité physique",
    "HeuresSommeil": "Heures de sommeil",
    "SanteGenerale": "Santé générale dégradée",
    "JoursMauvaiseSantePhysique": "Jours de mauvaise santé physique",
    "JoursMauvaiseSanteMentale": "Jours de mauvaise santé mentale",
    "Depression": "Dépression",
    "DifficulteMarche": "Difficulté à marcher",
    "Arthrite": "Arthrose/arthrite",
}


def charger_donnees():
    """Lit le fichier CSV et ajoute les 4 colonnes à prédire (1 = malade, 0 = non malade)."""
    df = pd.read_csv("donnees/donnees_sante.csv")

    # Maladie cardiaque = infarctus OU angine de poitrine
    # np.nan = valeur manquante : on ne sait pas si le patient est malade
    df["MaladieCardiaque"] = np.nan
    df.loc[(df["HadHeartAttack"] == "No") & (df["HadAngina"] == "No"), "MaladieCardiaque"] = 0
    df.loc[(df["HadHeartAttack"] == "Yes") | (df["HadAngina"] == "Yes"), "MaladieCardiaque"] = 1

    # Le prédiabète et le diabète de grossesse ne comptent pas comme un diabète
    df["Diabete"] = df["HadDiabetes"].map({
        "Yes": 1,
        "No": 0,
        "No, pre-diabetes or borderline diabetes": 0,
        "Yes, but only during pregnancy (female)": 0,
    })

    df["BPCO"] = df["HadCOPD"].map({"Yes": 1, "No": 0})
    df["AVC"] = df["HadStroke"].map({"Yes": 1, "No": 0})
    return df
