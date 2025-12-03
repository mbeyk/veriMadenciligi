import pandas as pd

df = pd.read_csv("dataSet.csv", header=None)

#Boş sütunları siler:
df = df.dropna(axis=1, how="all")


mapping = {
    "Hiç Yok": 0,
    "Hafif": 1,
    "Orta": 2,
    "Şiddetli": 3,
    "Yok": 0,
    "Var": 1,
}

df = df.replace(mapping)
df = df.infer_objects(copy=False)

df.to_csv("encoded_data.csv", index=False)

#vscodda kodu çalıştırmak için terminalden " python3 encoding.py " 
#demek gerekir.