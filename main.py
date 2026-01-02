import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Chargement
url = "heart_disease_uci.csv"
df = pd.read_csv(url)

# 2. Nettoyage initial (Crucial pour ce dataset de 920 lignes)
# On supprime 'id' (inutile) et 'dataset' (info géographique)
df = df.drop(['id', 'dataset'], axis=1)

# On filtre les colonnes avec trop de valeurs manquantes (>50% vides)
# 'ca', 'thal', 'slope' sont souvent vides dans ce fichier fusionné
df = df.drop(['ca', 'thal', 'slope'], axis=1)

# 3. Traitement des valeurs manquantes et encodage
# Séparation numérique / catégorielle
cat_cols = df.select_dtypes(include=['object']).columns
num_cols = df.select_dtypes(include=['number']).columns

# Remplir les trous (Numérique -> Moyenne, Catégoriel -> Valeur la plus fréquente)
num_imputer = SimpleImputer(strategy='mean')
df[num_cols] = num_imputer.fit_transform(df[num_cols])

cat_imputer = SimpleImputer(strategy='most_frequent')
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

# Transformation de la cible 'num' en binaire (0=Sain, 1=Malade)
# Dans ce fichier, 0=Sain, 1,2,3,4=Différents stades de maladie
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)
df = df.drop('num', axis=1) # On retire l'ancienne cible

# 4. Correction de l'erreur de Corrélation
# On encode temporairement les textes en chiffres juste pour la matrice
df_corr = df.copy()
le = LabelEncoder()
for col in df_corr.select_dtypes(include='object').columns:
    df_corr[col] = le.fit_transform(df_corr[col])

plt.figure(figsize=(10, 8))
sns.heatmap(df_corr.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Matrice de Corrélation (Corrigée)")
plt.show()

# 5. Préparation finale pour le Machine Learning
# Encodage One-Hot pour les variables catégorielles (ex: sex_Male, sex_Female)
df = pd.get_dummies(df, drop_first=True)

X = df.drop('target', axis=1)
y = df['target']

# Division
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalisation
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 6. Entraînement et Comparaison
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100),
    "SVM": SVC()
}

results = {}
print("\n--- RÉSULTATS ---")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"{name} Accuracy: {acc:.4f}")

# Graphique final
plt.bar(results.keys(), results.values(), color=['blue', 'green', 'red'])
plt.title("Comparaison des modèles")
plt.ylabel("Précision")
plt.ylim(0.7, 1.0)
plt.show()