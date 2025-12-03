from sklearn.preprocessing import StandardScaler
import pandas as pd
df = pd.read_csv("encoded_data.csv", header=0)

#dosyayı düzenlemek için:
df = df.drop([0,1])  
df.reset_index(drop=True, inplace=True)


df.rename(columns={"0": "halsizlik",
                   "1": "sac_dokulmesi",
                   "2": "bas_donmesi",
                   "3": "unutkanlik",
                   "4": "uyku_bozuklugu",
                   "5": "cilt_solgunlugu",
                   "6": "kas_kramplari",
                   "7": "kalp_carpintisi",
                   "8": "b12_eksikligi",
                   "9": "demir_eksikligi",
                   "10": "magnezyum_eksikligi",
                   }, inplace=True)


#StandardScaler ile Normalize adımları:
scaler = StandardScaler()
features = ["halsizlik", "sac_dokulmesi", "bas_donmesi", "unutkanlik",
            "uyku_bozuklugu", "cilt_solgunlugu", "kas_kramplari",
              "kalp_carpintisi"]

df[features] = scaler.fit_transform(df[features])



df.to_csv("encoded_data.csv", index=False)

print(df.head())

#test için: print(df[features].mean())  # yaklaşık 0 olmalı
#test için: print(df[features].std())   # yaklaşık 1 olmalı



#Eğer böyle bir veriyle model eğitirsen, büyük sayılar (kalp çarpıntısı) küçük sayılara göre daha fazla etkili olur.

#Bu durum özellikle mesafe tabanlı algoritmalar (KNN, K-Means, SVM) için problem yaratır.

#Çözüm: StandardScaler ile tüm öznitelikler ortalama 0, standart sapma 1 olacak şekilde ölçeklenir.