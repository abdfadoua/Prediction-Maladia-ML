"""Application web Flask : questionnaire, résultats, comparaison des modèles.

Lancement :  python app.py     puis ouvrir http://localhost:5000
"""
import joblib
import pandas as pd
from flask import Flask, redirect, render_template, request, send_from_directory, url_for

from config import ATTRIBUTS, MALADIES
from questions import EXEMPLES, QUESTIONS

app = Flask(__name__)
final = joblib.load("modele/modele_final.joblib")  # modèle entraîné par etape3_modelisation.py
metriques = pd.read_csv("resultats/metriques.csv")

# Limites acceptées pour chaque réponse numérique
LIMITES = {
    "age": (18, 100), "homme": (0, 1), "taille": (120, 220), "poids": (30, 250), "alcool": (0, 1), "sport": (0, 1),
    "sommeil": (3, 16), "sante": (1, 5), "jours_physique": (0, 30), "jours_mental": (0, 30), "marche": (0, 3),
    "depression": (0, 1), "arthrite": (0, 1),
}

# Précisions facultatives : affichées dans le résumé, mais jamais données au modèle
# (nos données d'entraînement ne distinguent pas, par exemple, 5 et 20 cigarettes par jour).
DETAILS_FACULTATIFS = ["cigarettes_jour", "arret_depuis", "verres_semaine", "type_alcool", "type_sport"]

DESCRIPTIONS = {
    "MaladieCardiaque": ("❤️", "Infarctus ou angine de poitrine"),
    "Diabete": ("🩸", "Trop de sucre dans le sang"),
    "BPCO": ("🫁", "Maladie des bronches qui gêne la respiration"),
    "AVC": ("🧠", "Accident vasculaire cérébral"),
}


# Noms affichés dans « Pourquoi ce résultat ? »
NOMS_SIMPLES = {
    "Age": "Votre âge", "Homme": "Votre sexe", "IMC": "Votre IMC", "Tabac": "Votre rapport au tabac",
    "Vapotage": "Votre rapport à la cigarette électronique",
    "Alcool": "Votre consommation d'alcool", "ActivitePhysique": "Votre activité physique",
    "HeuresSommeil": "Votre sommeil", "SanteGenerale": "Votre santé ressentie",
    "JoursMauvaiseSantePhysique": "Vos jours de mauvaise santé", "JoursMauvaiseSanteMentale": "Votre moral",
    "Depression": "Votre dépression", "DifficulteMarche": "Votre capacité à marcher",
    "Arthrite": "Votre arthrose/arthrite",
}


@app.template_filter("fr")
def nombre_francais(valeur, decimales=1):
    """12.345 -> « 12,3 »"""
    return f"{valeur:.{decimales}f}".replace(".", ",")


def lire_reponses(formulaire):
    """Vérifie les réponses. Lève une ValueError ou une KeyError si l'une manque ou est incorrecte."""
    reponses = {}
    for nom, (mini, maxi) in LIMITES.items():
        reponses[nom] = int(formulaire[nom])
        if not mini <= reponses[nom] <= maxi:
            raise ValueError(nom)
    reponses["tabac"] = formulaire["tabac"]
    if reponses["tabac"] not in ("jamais", "ancien", "actuel"):
        raise ValueError("tabac")
    reponses["vapote"] = formulaire["vapote"]
    if reponses["vapote"] not in ("jamais", "ancien", "actuel"):
        raise ValueError("vapote")
    for nom in DETAILS_FACULTATIFS:
        reponses[nom] = formulaire.get(nom)
    return reponses


def creer_patient(r):
    """Transforme les réponses en nombres, comme dans etape2_preparation.py."""
    imc = r["poids"] / (r["taille"] / 100) ** 2
    return pd.DataFrame([{
        "Age": min(r["age"], 82),  # « 80 ans et plus » est codé 82 dans les données
        "Homme": r["homme"],
        "IMC": min(imc, 60),
        "FumeurActuel": int(r["tabac"] == "actuel"),
        "AncienFumeur": int(r["tabac"] == "ancien"),
        "VapoteActuel": int(r["vapote"] == "actuel"),
        "AncienVapoteur": int(r["vapote"] == "ancien"),
        "Alcool": r["alcool"],
        "ActivitePhysique": r["sport"],
        "HeuresSommeil": r["sommeil"],
        "SanteGenerale": r["sante"],
        "JoursMauvaiseSantePhysique": r["jours_physique"],
        "JoursMauvaiseSanteMentale": r["jours_mental"],
        "Depression": r["depression"],
        # Le modèle a appris sur une vraie difficulté oui/non : les niveaux 2 (beaucoup) et 3 (pas du tout
        # sans aide) comptent comme "oui", les niveaux 0 et 1 (aucune ou légère gêne) comptent comme "non".
        "DifficulteMarche": int(r["marche"] >= 2),
        "Arthrite": r["arthrite"],
    }])[list(ATTRIBUTS)]


def trouver_raisons(modele, patient):
    """Renvoie les 4 réponses qui ont le plus influencé le résultat."""
    # Poids d'une réponse = coefficient de la régression x valeur normalisée.
    # Positif : la réponse augmente la probabilité. Négatif : elle la diminue.
    valeurs = modele["normalisation"].transform(patient)[0]
    coefficients = modele["modele"].coef_[0]
    poids = pd.Series(coefficients * valeurs, index=list(ATTRIBUTS))

    # Les deux colonnes du tabac (et celles du vapotage) viennent chacune d'une seule question : on les additionne
    poids["Tabac"] = poids["FumeurActuel"] + poids["AncienFumeur"]
    poids["Vapotage"] = poids["VapoteActuel"] + poids["AncienVapoteur"]
    poids = poids.drop(["FumeurActuel", "AncienFumeur", "VapoteActuel", "AncienVapoteur"])

    # On trie du plus important au moins important (sans tenir compte du signe)
    importance = poids.abs().sort_values(ascending=False)
    raisons = []
    for attribut in importance.index[:4]:
        raisons.append({
            "nom": NOMS_SIMPLES[attribut],
            "augmente": poids[attribut] > 0,
            "largeur": importance[attribut] / importance.max() * 100,   # longueur de la barre
        })
    return raisons


def resumer_reponses(r):
    """Phrases lisibles à partir des réponses, précisions facultatives comprises.

    Ces précisions (nombre de cigarettes, de verres, type de sport...) ne sont PAS
    données au modèle : elles n'existent pas dans les données d'entraînement. Elles
    servent uniquement à montrer à l'utilisateur qu'on a bien tenu compte de ses détails.
    """
    phrases = []

    if r["tabac"] == "actuel":
        phrases.append(f"Vous fumez environ {r.get('cigarettes_jour') or '?'} cigarettes par jour.")
    elif r["tabac"] == "ancien":
        phrases.append(f"Vous avez arrêté de fumer il y a environ {r.get('arret_depuis') or '?'} ans.")
    else:
        phrases.append("Vous n'avez jamais fumé.")

    if r["alcool"]:
        type_alcool = {"biere": "de la bière", "vin": "du vin", "fort": "de l'alcool fort",
                       "cocktail": "des cocktails"}.get(r.get("type_alcool"))
        fin = f", plutôt {type_alcool}" if type_alcool else ""
        phrases.append(f"Vous buvez environ {r.get('verres_semaine') or '?'} verres par semaine{fin}.")
    else:
        phrases.append("Vous n'avez pas bu d'alcool ces 30 derniers jours.")

    if r["sport"]:
        type_sport = {"leger": "de la marche ou du vélo tranquille", "modere": "un sport modéré",
                      "intense": "un sport intense", "physique": "un travail physique"}.get(r.get("type_sport"))
        phrases.append(f"Vous pratiquez plutôt {type_sport}." if type_sport
                       else "Vous avez une activité physique.")
    else:
        phrases.append("Vous n'avez pas bougé ces 30 derniers jours, en dehors du travail.")

    niveaux_marche = {
        0: "Vous marchez et montez les escaliers sans difficulté.",
        1: "Vous avez un peu de mal à marcher ou monter des escaliers, mais vous vous débrouillez seul(e).",
        2: "Vous avez beaucoup de mal à marcher ou monter des escaliers.",
        3: "Vous ne pouvez pas marcher sans aide.",
    }
    phrases.append(niveaux_marche[int(r["marche"])])

    return phrases


def predire(patient):
    """Renvoie, pour chaque maladie, la probabilité, l'alerte et les raisons du résultat."""
    resultats = []
    for maladie, nom in MALADIES.items():
        modele = final["modeles"][maladie]
        seuil = final["seuils"][maladie]
        proba = modele.predict_proba(patient)[0, 1]   # probabilité d'être malade
        icone, description = DESCRIPTIONS[maladie]

        resultats.append({
            "nom": nom,
            "icone": icone,
            "description": description,
            "proba": proba * 100,
            "moyenne": final["frequences"][maladie] * 100,
            "seuil": seuil * 100,
            "alerte": proba >= seuil,
            "raisons": trouver_raisons(modele, patient),
        })
    return resultats


# ---------------------------------------------------------------
# Les pages du site
# ---------------------------------------------------------------
@app.route("/")
def accueil():
    return render_template("accueil.html", exemples=EXEMPLES)


@app.route("/questionnaire", methods=["GET", "POST"])
def questionnaire():
    # En POST, on revient de la page de résultats : les réponses déjà données sont reprises
    return render_template("questionnaire.html", questions=QUESTIONS, reponses=request.form)


@app.route("/resultat", methods=["GET", "POST"])
def resultat():
    exemple = request.args.get("exemple")
    if exemple in EXEMPLES:
        reponses = EXEMPLES[exemple]["reponses"]
    else:
        try:
            reponses = lire_reponses(request.form)
        except (KeyError, ValueError):
            return redirect(url_for("questionnaire"))
    patient = creer_patient(reponses)
    return render_template("resultat.html", resultats=predire(patient), reponses=reponses, imc=patient["IMC"][0],
                           resume=resumer_reponses(reponses), exemple=EXEMPLES.get(exemple))


@app.route("/modeles")
def modeles():
    maladie = request.args.get("maladie", "Maladie cardiaque")
    seuil = request.args.get("seuil", "adapté")
    lignes = metriques[(metriques["Maladie"] == maladie) & (metriques["Seuil"] == seuil)]
    if lignes.empty:
        return redirect(url_for("modeles"))
    return render_template("modeles.html", maladies=MALADIES.values(), maladie=maladie, seuil=seuil,
                           lignes=lignes.to_dict("records"), final=final["nom"])


@app.route("/donnees")
def donnees():
    return render_template("donnees.html")


@app.route("/figures/<nom>")
def figure(nom):
    """Donne accès aux graphiques créés par les étapes 1 à 3."""
    return send_from_directory("figures", nom)


if __name__ == "__main__":
    app.run(debug=False, port=5000)
