import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("encoded_data.csv")


X = df[[
    "halsizlik",
    "sac_dokulmesi",
    "bas_donmesi",
    "unutkanlik",
    "uyku_bozuklugu",
    "cilt_solgunlugu",
    "kas_kramplari",
    "kalp_carpintisi"
]]

y = df["magnezyum_eksikligi"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n--- MLP (1 gizli katman, 32 nöron) ---")
mlp1 = MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=42)
mlp1.fit(X_train_scaled, y_train)
y_pred1 = mlp1.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred1))
print(classification_report(y_test, y_pred1))

print("\n--- MLP (2 gizli katman, 32-32 nöron) ---")
mlp2 = MLPClassifier(hidden_layer_sizes=(32, 32), max_iter=1000, random_state=42)
mlp2.fit(X_train_scaled, y_train)
y_pred2 = mlp2.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred2))
print(classification_report(y_test, y_pred2))

print("\n--- MLP (3 gizli katman, 32-32-32 nöron) ---")
mlp3 = MLPClassifier(hidden_layer_sizes=(32, 32, 32), max_iter=1000, random_state=42)
mlp3.fit(X_train_scaled, y_train)
y_pred3 = mlp3.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred3))
print(classification_report(y_test, y_pred3))