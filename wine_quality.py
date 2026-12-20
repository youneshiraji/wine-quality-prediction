"""Prédiction de la qualité du vin rouge (bon / mauvais) avec Random Forest et Gradient Boosting."""

import os

import matplotlib
matplotlib.use("Agg")  # Les graphiques sont enregistrés dans figures/ au lieu d'être affichés
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split

DOSSIER = os.path.dirname(os.path.abspath(__file__))
DOSSIER_FIGURES = os.path.join(DOSSIER, "figures")
os.makedirs(DOSSIER_FIGURES, exist_ok=True)

# Charger les données (1599 vins rouges, séparateur ";")
data = pd.read_csv(os.path.join(DOSSIER, "data", "winequality-red.csv"), sep=";")
print(data.info())

# On applique le seuil AVANT l'entraînement : si quality > 5 (donc 6, 7 ou 8) le vin est "good" (1), sinon "bad" (0).
# Ainsi les modèles apprennent directement à distinguer un bon vin d'un mauvais, et les métriques mesurent bien cela.
seuil_classification = 5
X = data.drop("quality", axis=1)
y = (data["quality"] > seuil_classification).astype(int)
print("\nRépartition des classes (0 = bad, 1 = good) :")
print(y.value_counts())

# Diviser les données : 80% entraînement, 20% test (stratify garde la même proportion good/bad des deux côtés)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Les deux modèles et les hyperparamètres à optimiser par validation croisée
modeles = {
    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": [100, 300],
            "max_depth": [None, 10, 20],
            "min_samples_leaf": [1, 2, 4],
        },
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=42),
        {
            "n_estimators": [100, 300],
            "learning_rate": [0.01, 0.1],
            "max_depth": [3, 5],
        },
    ),
}

resultats = {}
for nom, (modele, param_grid) in modeles.items():
    print("\n" + "=" * 40 + f"\n{nom}\n" + "=" * 40)

    # Utiliser la validation croisée (5 plis) pour optimiser les hyperparamètres
    grid_search = GridSearchCV(modele, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
    grid_search.fit(X_train, y_train)
    print("Meilleurs hyperparamètres :", grid_search.best_params_)

    # Utiliser le meilleur modèle pour faire des prédictions sur le jeu de test
    meilleur_modele = grid_search.best_estimator_
    predictions = meilleur_modele.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy (test) : {accuracy:.3f}")
    print(classification_report(y_test, predictions, target_names=["bad", "good"]))
    resultats[nom] = (meilleur_modele, accuracy)

    # Matrice de confusion
    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(4, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["bad", "good"], yticklabels=["bad", "good"])
    plt.xlabel("Prédit")
    plt.ylabel("Réel")
    plt.title(f"Matrice de confusion – {nom}")
    plt.tight_layout()
    plt.savefig(os.path.join(DOSSIER_FIGURES, f"confusion_{nom.lower().replace(' ', '_')}.png"), dpi=120)
    plt.close()

# Importance des variables pour le meilleur modèle
nom_meilleur = max(resultats, key=lambda n: resultats[n][1])
meilleur_modele = resultats[nom_meilleur][0]
importances = pd.Series(meilleur_modele.feature_importances_, index=X.columns).sort_values()
print(f"\nImportance des variables ({nom_meilleur}) :")
print(importances.sort_values(ascending=False).round(3))

plt.figure(figsize=(6, 4))
importances.plot.barh(color="#7b2d43")
plt.title(f"Importance des variables – {nom_meilleur}")
plt.tight_layout()
plt.savefig(os.path.join(DOSSIER_FIGURES, "feature_importance.png"), dpi=120)
plt.close()
