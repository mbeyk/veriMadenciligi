import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("encoded_data.csv")

#b12yi ele alalım:
X = df[["halsizlik", "sac_dokulmesi", "bas_donmesi", "unutkanlik",
        "uyku_bozuklugu", "cilt_solgunlugu", "kas_kramplari", "kalp_carpintisi"]]

y = df["magnezyum_eksikligi"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test) 



# k=3 için
knn3 = KNeighborsClassifier(n_neighbors=3)
knn3.fit(X_train_scaled, y_train)

y_pred3 = knn3.predict(X_test_scaled)
print("K=3 Accuracy:", accuracy_score(y_test, y_pred3))

# k=7 için
knn7 = KNeighborsClassifier(n_neighbors=7)
knn7.fit(X_train_scaled, y_train)

y_pred7 = knn7.predict(X_test_scaled)
print("K=7 Accuracy:", accuracy_score(y_test, y_pred7))

# k11 için
knn11 = KNeighborsClassifier(n_neighbors=11)
knn11.fit(X_train_scaled, y_train)

y_pred11 = knn11.predict(X_test_scaled)
print("K=11 Accuracy:", accuracy_score(y_test, y_pred11))


print("Classification Report (K=3)")
print(classification_report(y_test, y_pred3))

