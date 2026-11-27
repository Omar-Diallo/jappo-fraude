# modele.py · MIA 506, journée 1 · votre code des étapes 1 à 9, rassemblé par la page du cours.
# Le service app.py importe ce fichier : il lit les données, entraîne le modèle et définit predire().

# ---------------- étape 1 ----------------
import pandas as pd

df = pd.read_csv("jappo_transactions.csv", parse_dates=["date_heure"])
print(df.shape[0], "opérations,", df.shape[1], "colonnes")
df.head(8)

# ---------------- étape 2 ----------------
nb_fraudes = (df["fraude"]==1).sum()   # le nombre d'opérations dont la colonne fraude vaut 1
taux_fraude = 100 * df["fraude"].mean() # la part des fraudes, en % (par exemple 2.5)

print(nb_fraudes, "fraudes, soit", taux_fraude, "% des opérations")

# ---------------- étape 3 ----------------
part_appareil_fraude = 100 * df[df["fraude"] == 1]["nouvel_appareil"].mean()      # en % : parmi les fraudes, la part faite depuis un nouvel appareil
part_appareil_honnete = 100 * df[df["fraude"] == 0]["nouvel_appareil"].mean()    # en % : la même part parmi les opérations honnêtes

print(part_appareil_fraude, part_appareil_honnete)

# Explorez ensuite librement. Deux exemples à adapter :
df.groupby("fraude")["montant_fcfa"].mean()
# df.groupby(df["date_heure"].dt.hour)["fraude"].mean()

# ---------------- étape 4 ----------------
coupure = pd.Timestamp("2026-10-25")
train = df[df["date_heure"] < coupure]    # les opérations avant le 25 octobre 2026
test = df[df["date_heure"] >= coupure]     # les opérations à partir du 25 octobre 2026

print(len(train), "opérations pour entraîner,", len(test), "pour tester")

# ---------------- étape 5 ----------------
def preparer(d):
   d = d.copy()
   d["date_heure"] = pd.to_datetime(d["date_heure"]) # sur le serveur, la date arrive comme un texte
   X = pd.DataFrame(index=d.index)
   X["montant_fcfa"] = d["montant_fcfa"]
   X["nouvel_appareil"] = d["nouvel_appareil"]
   X["nouveau_beneficiaire"] = d["nouveau_beneficiaire"]
   X["anciennete_compte_jours"] = d["anciennete_compte_jours"]

   #X["solde_avant_fcfa"] = d["solde_avant_fcfa"]

   #X["ratio_montant_solde"] = d["montant_fcfa"] / (d["solde_avant_fcfa"] + 1)

   X["nb_operations_24h"] = d["nb_operations_24h"]

   #X["est_retrait"] = (d["type_operation"] == "retrait").astype(float)
   #X["est_envoi"] = (d["type_operation"] == "envoi").astype(float)

   #X["part_du_solde"] = d["montant_fcfa"] / (d["solde_avant_fcfa"] + 1)

   return X

X_train, y_train = preparer(train), train["fraude"]
X_test, y_test = preparer(test), test["fraude"]
print(X_train.shape)
X_train.head()

# ---------------- étape 6 ----------------
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

modele = Pipeline([
    ("echelle", StandardScaler()),
    ("model", LogisticRegression(
        class_weight="balanced",
        max_iter=2000
    ))
])

modele.fit(X_train, y_train)

print("Modèle entraîné :", modele)

# ---------------- étape 7 ----------------
SEUIL = 0.96
proba = modele.predict_proba(X_test)[:, 1]     # la probabilité de fraude de chaque opération de test

fraudes_bloquees = ((proba >= SEUIL) & (y_test == 1)).sum()   # fraudes dont la probabilité atteint le seuil
fraudes_passees = ((proba < SEUIL) & (y_test == 1)).sum()     # fraudes sous le seuil
honnetes_bloques = ((proba >= SEUIL) & (y_test == 0)).sum()   # opérations honnêtes dont la probabilité atteint le seuil

print(fraudes_bloquees, "fraudes bloquées,", fraudes_passees, "fraudes passées,", honnetes_bloques, "clients honnêtes bloqués")

# ---------------- étape 8 ----------------
proba = modele.predict_proba(X_test)[:, 1]
lignes = []
for s in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    b = proba >= s
    lignes.append({"seuil": s,
                   "fraudes_bloquees": int((b & (y_test == 1)).sum()),
                   "honnetes_bloques": int((b & (y_test == 0)).sum())})
print(pd.DataFrame(lignes).to_string(index=False))

SEUIL_FINAL = 0.96      # votre seuil : au plus 100 clients honnêtes bloqués

# ---------------- étape 9 ----------------
import pandas as pd

VARIABLES_BRUTES = ["date_heure", "type_operation", "montant_fcfa", "solde_avant_fcfa",
                    "anciennete_compte_jours", "nb_operations_24h", "nouveau_beneficiaire", "nouvel_appareil"]

# Les types d'opération que le modèle a vus à l'entraînement
TYPES_CONNUS = set(train["type_operation"].unique())

def predire(operation):
    # 1. Champs manquants
    manquants = [c for c in VARIABLES_BRUTES if c not in operation]
    if manquants:
        return {"erreur": "champs manquants : " + ", ".join(manquants)}

    # 2. Type d'opération jamais vu par le modèle
    if operation["type_operation"] not in TYPES_CONNUS:
        return {"erreur": "type_operation inconnu : " + str(operation["type_operation"])
                          + " (types acceptés : " + ", ".join(sorted(TYPES_CONNUS)) + ")"}

    # 3. Probabilité, puis décision selon le seuil
    X = preparer(pd.DataFrame([operation]))[X_train.columns]
    p = float(modele.predict_proba(X)[0, 1])
    return {"probabilite_fraude": p,
            "decision": "bloquer" if p >= SEUIL_FINAL else "accepter"}

# Une opération suspecte : 03h12, nouvel appareil, nouveau bénéficiaire, presque tout le solde
suspecte = {"date_heure": "2026-11-20 03:12:00", "type_operation": "envoi", "montant_fcfa": 180000,
            "solde_avant_fcfa": 185000, "anciennete_compte_jours": 900, "nb_operations_24h": 6,
            "nouveau_beneficiaire": 1, "nouvel_appareil": 1}
# Une opération ordinaire : un paiement chez un commerçant en fin de matinée
ordinaire = {"date_heure": "2026-11-20 11:40:00", "type_operation": "paiement_marchand", "montant_fcfa": 3500,
             "solde_avant_fcfa": 42000, "anciennete_compte_jours": 650, "nb_operations_24h": 2,
             "nouveau_beneficiaire": 0, "nouvel_appareil": 0}

print(predire(suspecte))
print(predire(ordinaire))

# Vos tests (au moins trois) :
op = dict(ordinaire); del op["montant_fcfa"]
assert "montant_fcfa" in predire(op)["erreur"]

op = dict(ordinaire); del op["nouvel_appareil"]; del op["solde_avant_fcfa"]
assert "nouvel_appareil" in predire(op)["erreur"] and "solde_avant_fcfa" in predire(op)["erreur"]

assert predire(suspecte)["decision"] == "bloquer"
assert predire(ordinaire)["decision"] == "accepter"

# Type d'opération inconnu -> erreur, pas de probabilité
op = dict(suspecte); op["type_operation"] = "virement"
r = predire(op)
assert "erreur" in r and "virement" in r["erreur"] and "probabilite_fraude" not in r

print("Tous les tests passent")