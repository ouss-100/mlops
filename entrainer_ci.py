# ===== 1. Importer les bibliothèques =====
from pathlib import Path
import shutil
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ===== 2. Lire et préparer les données =====
data_path = Path("churn_data.csv")
if not data_path.exists():
    data_path = Path(__file__).resolve().parent / "src" / "churn_data.csv"

df = pd.read_csv(data_path)
# get_dummies : transformer le texte « abonnement » en colonnes 0/1
X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

# ===== 3. Entraîner le modèle =====
# random_state=42 : même résultat à chaque exécution (indispensable en CI)
modele = RandomForestClassifier(n_estimators=100, random_state=42)
modele.fit(X, y)

# ===== 4. Écrire le modèle dans le dossier « model » =====
# save_model refuse d'écrire dans un dossier non vide : on supprime l'ancien d'abord
shutil.rmtree("model", ignore_errors=True)
mlflow.sklearn.save_model(modele, "model", serialization_format="cloudpickle")
print("Modèle entraîné et écrit dans le dossier model/")
