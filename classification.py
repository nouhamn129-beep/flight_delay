import pandas as pd
X_train = pd.read_parquet("X_train.parquet")
X_test = pd.read_parquet("X_test.parquet")
y_train = pd.read_parquet("y_train.parquet")["RETARD_15"]
y_test = pd.read_parquet("y_test.parquet")["RETARD_15"]
print("X_train :", X_train.shape)
print("X_test :", X_test.shape)
print("y_train :", y_train.shape)
print("y_test :", y_test.shape)
print(y_train.value_counts())
print(y_test.value_counts())
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

modele = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

modele.fit(X_train_scaled, y_train)

y_pred = modele.predict(X_test_scaled)

print("Entraînement terminé")
print(y_pred[:20])
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred))
print("Recall :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred))
from sklearn.tree import DecisionTreeClassifier

arbre = DecisionTreeClassifier(
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

arbre.fit(X_train, y_train)

y_pred_arbre = arbre.predict(X_test)

print("Arbre de décision")
print("Accuracy :", accuracy_score(y_test, y_pred_arbre))
print("Precision :", precision_score(y_test, y_pred_arbre))
print("Recall :", recall_score(y_test, y_pred_arbre))
print("F1-score :", f1_score(y_test, y_pred_arbre))

print("Matrice de confusion :")
print(confusion_matrix(y_test, y_pred_arbre))
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Régression Logistique")
plt.savefig("matrice_logistique.png")
plt.show()

ConfusionMatrixDisplay.from_predictions(y_test, y_pred_arbre)
plt.title("Arbre de Décision")
plt.savefig("matrice_arbre.png")
plt.show()
resultats = pd.DataFrame({
    "Modele": ["Regression Logistique", "Arbre de Decision"],
    "Accuracy": [
        accuracy_score(y_test, y_pred),
        accuracy_score(y_test, y_pred_arbre)
    ],
    "Precision": [
        precision_score(y_test, y_pred),
        precision_score(y_test, y_pred_arbre)
    ],
    "Recall": [
        recall_score(y_test, y_pred),
        recall_score(y_test, y_pred_arbre)
    ],
    "F1-score": [
        f1_score(y_test, y_pred),
        f1_score(y_test, y_pred_arbre)
    ]
})

print(resultats)

resultats.to_excel("Resultats_Classification.xlsx", index=False)
resultats.set_index("Modele").plot(kind="bar", figsize=(10, 6))

plt.title("Comparaison des modeles de classification")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("Comparaison_Classification.png", dpi=300)
plt.show()
import joblib

joblib.dump(modele, "modele_logistique.pkl")
joblib.dump(arbre, "modele_arbre.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Sauvegarde terminee")