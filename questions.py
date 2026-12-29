"""Les questions posées à l'utilisateur. Pour modifier un texte, c'est ici.

Trois types de questions :
  "choix"   : l'utilisateur clique sur une carte
  "curseur" : l'utilisateur fait glisser un curseur
  "mesures" : l'utilisateur saisit sa taille et son poids

Une question de type "choix" peut avoir une clé "suivi" : une liste de questions
supplémentaires (même structure, "curseur" ou "choix") affichées juste en dessous,
UNIQUEMENT quand la réponse donnée est dans leur liste "si". Ces précisions ne sont
PAS utilisées par le modèle (nos données d'entraînement ne vont pas aussi loin) :
elles servent seulement à enrichir le résumé affiché sur la page de résultats.
"""

QUESTIONS = [
    {
        "nom": "age", "type": "curseur", "min": 18, "max": 100, "defaut": 40, "unite": "ans",
        "titre": "Quel âge avez-vous ?",
        "aide": "Faites glisser le curseur. Le modèle a été entraîné sur des adultes de 18 ans et plus.",
    },
    {
        "nom": "homme", "type": "choix",
        "titre": "Quel est votre sexe ?",
        "aide": "Certaines maladies ne touchent pas autant les hommes que les femmes.",
        "choix": [("0", "👩", "Femme", ""), ("1", "👨", "Homme", "")],
    },
    {
        "nom": "mesures", "type": "mesures",
        "titre": "Quels sont votre taille et votre poids ?",
        "aide": "Une valeur approximative suffit. Elles servent à calculer votre indice de masse corporelle (IMC).",
    },
    {
        "nom": "tabac", "type": "choix",
        "titre": "Fumez-vous ?",
        "aide": "On parle ici de cigarettes, pas de cigarette électronique.",
        "choix": [
            ("jamais", "🚭", "Je n'ai jamais fumé", "Ou moins de 100 cigarettes (5 paquets) dans toute ma vie"),
            ("ancien", "🕰️", "J'ai arrêté", "J'ai fumé au moins 100 cigarettes, mais plus maintenant"),
            ("actuel", "🚬", "Oui, je fume", "Tous les jours ou de temps en temps"),
        ],
        "suivi": [
            {
                "nom": "cigarettes_jour", "si": ["actuel"], "type": "curseur",
                "min": 1, "max": 40, "defaut": 10, "unite": "cigarettes/jour",
                "titre": "Combien de cigarettes fumez-vous en moyenne par jour ?",
            },
            {
                "nom": "arret_depuis", "si": ["ancien"], "type": "curseur",
                "min": 0, "max": 50, "defaut": 5, "unite": "ans",
                "titre": "Depuis combien d'années avez-vous arrêté de fumer ?",
            },
        ],
    },
    {
        "nom": "vapote", "type": "choix",
        "titre": "Avez-vous déjà vapoté (cigarette électronique) ?",
        "aide": "On parle ici de cigarette électronique, pas de tabac classique.",
        "choix": [
            ("jamais", "🚭", "Je n'ai jamais vapoté", "Jamais utilisé de cigarette électronique"),
            ("ancien", "🕰️", "J'ai arrêté", "J'ai vapoté avant, mais plus maintenant"),
            ("actuel", "💨", "Oui, je vapote", "Tous les jours ou de temps en temps"),
        ],
    },
    {
        "nom": "alcool", "type": "choix",
        "titre": "Avez-vous bu de l'alcool ces 30 derniers jours ?",
        "aide": "Un seul verre suffit pour répondre oui : bière, vin, cocktail ou alcool fort.",
        "choix": [("1", "🍷", "Oui", "Au moins un verre"), ("0", "💧", "Non", "Aucun verre")],
        "suivi": [
            {
                "nom": "verres_semaine", "si": ["1"], "type": "curseur",
                "min": 1, "max": 30, "defaut": 3, "unite": "verres/semaine",
                "titre": "Combien de verres buvez-vous en moyenne par semaine ?",
            },
            {
                "nom": "type_alcool", "si": ["1"], "type": "choix",
                "titre": "Quel type d'alcool buvez-vous le plus souvent ?",
                "choix": [
                    ("biere", "🍺", "Bière", ""),
                    ("vin", "🍷", "Vin", ""),
                    ("fort", "🥃", "Alcool fort", "Whisky, vodka, rhum..."),
                    ("cocktail", "🍹", "Cocktail / mélange", ""),
                ],
            },
        ],
    },
    {
        "nom": "sport", "type": "choix",
        "titre": "Avez-vous bougé ces 30 derniers jours ?",
        "aide": "Toute activité physique en dehors du travail compte : marche, vélo, course, jardinage, sport...",
        "choix": [("1", "🏃", "Oui", "Au moins une fois"), ("0", "🛋️", "Non", "Aucune activité en dehors du travail")],
        "suivi": [
            {
                "nom": "type_sport", "si": ["1"], "type": "choix",
                "titre": "Quel type d'effort physique pratiquez-vous le plus souvent ?",
                "choix": [
                    ("leger", "🚶", "Marche ou vélo tranquille", ""),
                    ("modere", "🏃", "Sport modéré", "Course, natation, vélo soutenu..."),
                    ("intense", "🏋️", "Sport intense", "Musculation, compétition..."),
                    ("physique", "🧹", "Travail physique", "Jardinage, bricolage, ménage..."),
                ],
            },
        ],
    },
    {
        "nom": "sommeil", "type": "curseur", "min": 3, "max": 16, "defaut": 7, "unite": "heures",
        "titre": "Combien d'heures dormez-vous par jour ?",
        "aide": "Donnez une moyenne sur 24 heures, siestes comprises.",
    },
    {
        "nom": "sante", "type": "choix",
        "titre": "En général, comment jugez-vous votre santé ?",
        "aide": "Répondez selon votre ressenti : il n'y a pas de bonne ou de mauvaise réponse.",
        "choix": [
            ("1", "😄", "Excellente", "Je me sens en pleine forme"),
            ("2", "🙂", "Très bonne", "Rien de gênant"),
            ("3", "😐", "Bonne", "Quelques petits soucis"),
            ("4", "😕", "Moyenne", "Des problèmes réguliers"),
            ("5", "😣", "Mauvaise", "Ma santé me gêne souvent"),
        ],
    },
    {
        "nom": "jours_physique", "type": "curseur", "min": 0, "max": 30, "defaut": 0, "unite": "jours sur 30",
        "titre": "Pendant combien de jours votre corps n'allait-il pas bien ?",
        "aide": "Sur les 30 derniers jours : maladie, blessure, douleur ou grande fatigue. Laissez 0 si tout allait bien.",
    },
    {
        "nom": "jours_mental", "type": "curseur", "min": 0, "max": 30, "defaut": 0, "unite": "jours sur 30",
        "titre": "Pendant combien de jours votre moral n'allait-il pas bien ?",
        "aide": "Sur les 30 derniers jours : stress, déprime ou émotions difficiles. Laissez 0 si tout allait bien.",
    },
    {
        "nom": "depression", "type": "choix",
        "titre": "Un médecin vous a-t-il déjà dit que vous aviez une dépression ?",
        "aide": "On parle d'un diagnostic de dépression ou de trouble dépressif, pas d'un simple coup de blues.",
        "choix": [("1", "😔", "Oui", "Diagnostic posé par un professionnel de santé"), ("0", "🙂", "Non", "Jamais de diagnostic")],
    },
    {
        "nom": "marche", "type": "choix",
        "titre": "Avez-vous du mal à marcher ou à monter un escalier ?",
        "aide": "On parle d'une difficulté qui dure, pas d'un essoufflement passager. Le modèle regroupe « beaucoup » et "
                "« je ne peux pas du tout » comme une vraie difficulté.",
        "choix": [
            ("0", "🚶", "Non, aucune difficulté", "Je me déplace sans problème"),
            ("1", "🙂", "Un peu, mais je me débrouille seul(e)", "Léger essoufflement ou gêne, rien de grave"),
            ("2", "🦯", "Oui, beaucoup de difficulté", "Je dois m'arrêter souvent ou me faire aider"),
            ("3", "🧑‍🦽", "Je ne peux pas du tout sans aide", "Fauteuil, canne, ou l'aide d'une autre personne"),
        ],
    },
    {
        "nom": "arthrite", "type": "choix",
        "titre": "Un médecin vous a-t-il déjà dit que vous aviez de l'arthrose ou de l'arthrite ?",
        "aide": "Ces deux maladies touchent les articulations et deviennent plus fréquentes avec l'âge.",
        "choix": [("1", "🦴", "Oui", "Diagnostic posé par un professionnel de santé"), ("0", "✅", "Non", "Jamais de diagnostic")],
    },
]

# Profils prêts à l'emploi, pratiques pour une démonstration
EXEMPLES = {
    "jeune": {
        "icone": "🏃‍♀️", "titre": "Léa, 25 ans", "texte": "Sportive, non-fumeuse",
        "reponses": dict(age=25, homme=0, taille=168, poids=60, tabac="jamais", vapote="jamais", alcool=1,
                         verres_semaine=2, type_alcool="vin", sport=1, type_sport="modere", sommeil=8, sante=1,
                         jours_physique=0, jours_mental=2, depression=0, marche=0, arthrite=0),
    },
    "adulte": {
        "icone": "👨‍💼", "titre": "Marc, 55 ans", "texte": "En surpoids, ancien fumeur",
        "reponses": dict(age=55, homme=1, taille=175, poids=105, tabac="ancien", arret_depuis=10, vapote="jamais",
                         alcool=0, sport=0, sommeil=6, sante=4, jours_physique=5, jours_mental=3, depression=0,
                         marche=0, arthrite=1),
    },
    "senior": {
        "icone": "👴", "titre": "Paul, 74 ans", "texte": "Fumeur, santé fragile",
        "reponses": dict(age=74, homme=1, taille=172, poids=80, tabac="actuel", cigarettes_jour=15, vapote="jamais",
                         alcool=0, sport=0, sommeil=6, sante=5, jours_physique=20, jours_mental=10, depression=1,
                         marche=2, arthrite=1),
    },
}
