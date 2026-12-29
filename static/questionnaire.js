// Questionnaire : affiche une question à la fois et vérifie les réponses.
const formulaire = document.getElementById("questionnaire");
const etapes = [...document.querySelectorAll(".etape")];
const bouton = (id) => document.getElementById(id);
let actuelle = 0;

// Montre la question numéro n et cache les autres
function afficher(n) {
  actuelle = n;
  etapes.forEach((etape, i) => (etape.hidden = i !== n));
  bouton("compteur").textContent = `Question ${n + 1} sur ${etapes.length}`;
  bouton("barre").style.width = `${((n + 1) / etapes.length) * 100}%`;
  bouton("precedent").style.visibility = n === 0 ? "hidden" : "visible";
  bouton("suivant").hidden = n === etapes.length - 1;
  bouton("envoyer").hidden = n !== etapes.length - 1;
  bouton("erreur").textContent = "";
  etapes[n].querySelector("legend").focus();
}

// Renvoie true si la question affichée a une réponse correcte, sinon explique le problème
function reponseValide() {
  const etape = etapes[actuelle];
  let message = "";
  if (etape.dataset.type === "choix" && !etape.querySelector("input:checked")) {
    message = "Choisissez une réponse pour continuer.";
  }
  if (etape.dataset.type === "mesures" && [...etape.querySelectorAll("input")].some((champ) => !champ.checkValidity())) {
    message = "Indiquez une taille entre 120 et 220 cm et un poids entre 30 et 250 kg, sans virgule.";
  }
  bouton("erreur").textContent = message;
  return message === "";
}

function continuer() {
  if (!reponseValide()) return;
  if (actuelle < etapes.length - 1) afficher(actuelle + 1);
  else formulaire.submit();
}

bouton("suivant").addEventListener("click", continuer);
bouton("precedent").addEventListener("click", () => afficher(actuelle - 1));

// La touche Entrée passe à la question suivante au lieu d'envoyer le formulaire
formulaire.addEventListener("submit", (evenement) => {
  evenement.preventDefault();
  continuer();
});

// Précisions facultatives (ex. nombre de cigarettes) : affichées seulement si la réponse
// de la question principale correspond. Ne changent jamais la prédiction, juste le résumé.
function actualiserSuivis() {
  document.querySelectorAll("[data-suivi-de]").forEach((bloc) => {
    const champ = formulaire.querySelector(`input[name="${bloc.dataset.suiviDe}"]:checked`);
    bloc.hidden = !champ || !bloc.dataset.suiviSi.split(",").includes(champ.value);
  });
}
formulaire.addEventListener("change", actualiserSuivis);
actualiserSuivis();

// Un clic sur une carte de question principale passe directement à la question suivante.
// (Au clavier, les flèches changent la réponse : on attend alors « Continuer ».)
// Si la réponse choisie révèle une précision facultative, on laisse le temps de la remplir.
document.querySelectorAll(".etape > .choix label").forEach((carte) => {
  carte.addEventListener("pointerup", () => {
    const etape = carte.closest(".etape");
    const input = carte.querySelector("input");
    if (etape.dataset.suiviValeurs.split(",").includes(input.value)) return;
    const question = actuelle;
    setTimeout(() => {
      if (actuelle === question && question < etapes.length - 1 && input.checked) continuer();
    }, 350);
  });
});

// Curseurs : affiche la valeur et active les boutons − et +
document.querySelectorAll(".curseur").forEach((bloc) => {
  const curseur = bloc.querySelector("input");
  const actualiser = () => {
    bloc.querySelector("output").textContent = curseur.value;
    const part = ((curseur.value - curseur.min) / (curseur.max - curseur.min)) * 100;
    curseur.style.setProperty("--part", `${part}%`);
  };
  curseur.addEventListener("input", actualiser);
  bloc.querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => {
      curseur.value = Number(curseur.value) + Number(b.dataset.pas);
      actualiser();
    })
  );
  actualiser();
});

// Le message d'erreur disparaît dès que l'utilisateur corrige sa réponse
formulaire.addEventListener("input", () => (bouton("erreur").textContent = ""));

// Calcul de l'IMC pendant la saisie
function calculerImc() {
  const taille = Number(formulaire.taille.value) / 100;
  const poids = Number(formulaire.poids.value);
  if (!formulaire.taille.checkValidity() || !formulaire.poids.checkValidity()) {
    bouton("imc").textContent = "Votre IMC s'affichera ici.";
    return;
  }
  const imc = poids / taille ** 2;
  let categorie = "obésité";
  if (imc < 18.5) categorie = "maigreur";
  else if (imc < 25) categorie = "corpulence normale";
  else if (imc < 30) categorie = "surpoids";
  bouton("imc").innerHTML = `IMC : <b>${imc.toFixed(1).replace(".", ",")}</b> (${categorie})`;
}
formulaire.taille.addEventListener("input", calculerImc);
formulaire.poids.addEventListener("input", calculerImc);

calculerImc();
afficher(0);
