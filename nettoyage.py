import pandas as pd
import numpy as np
df = pd.read_parquet("flights_base.parquet")
print("Dimensions :", df.shape)
print("\nColonnes :")
print(df.dtypes)
print("\nValeurs manquantes :")
print(df.isnull().sum())
print("\nDoublons :", df.duplicated().sum())
print(df.isnull().sum().to_string())
print("Vols annulés :", (df["CANCELLED"] == 1).sum())
print("Vols déviés :", (df["DIVERTED"] == 1).sum())
df = df[
    (df["CANCELLED"] == 0) &
    (df["DIVERTED"] == 0)
].copy()
df = df.dropna(subset=["ARR_DELAY"])
print("Dimensions après filtrage :", df.shape)
print("Valeurs manquantes ARR_DELAY :", df["ARR_DELAY"].isna().sum())
df["RETARD_15"] = (df["ARR_DELAY"] > 15).astype(int)
print("Distribution de la cible :")
print(df["RETARD_15"].value_counts())
print("\nPourcentages :")
print(df["RETARD_15"].value_counts(normalize=True) * 100)
def convertir_hhmm(serie):
    valeurs = pd.to_numeric(serie, errors="coerce")
    heures = valeurs // 100
    minutes = valeurs % 100
    valide = (
        ((heures >= 0) & (heures < 24) & (minutes >= 0) & (minutes < 60))
        | (valeurs == 2400)
    )
    resultat = heures * 60 + minutes
    resultat = resultat.where(valide)
    resultat = resultat.mask(valeurs == 2400, 0)
    return resultat
df["CRS_DEP_TIME_MIN"] = convertir_hhmm(df["CRS_DEP_TIME"])
df["CRS_ARR_TIME_MIN"] = convertir_hhmm(df["CRS_ARR_TIME"])
print(df[[
    "CRS_DEP_TIME",
    "CRS_DEP_TIME_MIN",
    "CRS_ARR_TIME",
    "CRS_ARR_TIME_MIN"
]].head(10))
print("\nHoraires invalides :")
print(df[["CRS_DEP_TIME_MIN", "CRS_ARR_TIME_MIN"]].isna().sum())
colonnes = ["ARR_DELAY", "DISTANCE", "CRS_ELAPSED_TIME"]

print(df[colonnes].describe().to_string())

print("\nDistances nulles ou négatives :")
print((df["DISTANCE"] <= 0).sum())

print("\nDurées programmées nulles ou négatives :")
print((df["CRS_ELAPSED_TIME"] <= 0).sum())

print("\nRetards supérieurs à 24 heures :")
print((df["ARR_DELAY"] > 1440).sum())

print("\nRetards inférieurs à -24 heures :")
print((df["ARR_DELAY"] < -1440).sum())

print("\nDurées programmées manquantes :")
print(df["CRS_ELAPSED_TIME"].isna().sum())
retards_extremes = df[df["ARR_DELAY"] > 1440]

print("Nombre de retards extrêmes :", len(retards_extremes))

print(retards_extremes[
    ["FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST",
     "ARR_DELAY", "DEP_DELAY", "DISTANCE"]
].head(15).to_string(index=False))

print("\nStatistiques des retards extrêmes :")
print(retards_extremes["ARR_DELAY"].describe())
variables_exclues = [
    "ARR_DELAY",
    "DEP_DELAY",
    "DEP_TIME",
    "ARR_TIME",
    "TAXI_OUT",
    "TAXI_IN",
    "WHEELS_OFF",
    "WHEELS_ON",
    "ELAPSED_TIME",
    "AIR_TIME",
    "CANCELLED",
    "CANCELLATION_CODE",
    "DIVERTED",
    "DELAY_DUE_CARRIER",
    "DELAY_DUE_WEATHER",
    "DELAY_DUE_NAS",
    "DELAY_DUE_SECURITY",
    "DELAY_DUE_LATE_AIRCRAFT"
]

df = df.drop(columns=variables_exclues)

print("Dimensions finales :", df.shape)

print("\nColonnes restantes :")
print(df.columns.tolist())

print("\nValeurs manquantes restantes :")
print(df.isnull().sum().to_string())
df = df.drop(columns=[
    "CRS_DEP_TIME",
    "CRS_ARR_TIME"
])

df.to_parquet("flights_clean.parquet", index=False)

pd.DataFrame({
    "Variable_exclue": variables_exclues + [
        "CRS_DEP_TIME",
        "CRS_ARR_TIME"
    ]
}).to_csv("variables_exclues.csv", index=False)

print("Dimensions finales :", df.shape)
print("Valeurs manquantes :", df.isnull().sum().sum())
print("Fichiers sauvegardés avec succès")