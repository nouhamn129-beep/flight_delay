import pandas as pd

df = pd.read_parquet("flights_clean.parquet")

df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])

df["MOIS"] = df["FL_DATE"].dt.month
df["JOUR"] = df["FL_DATE"].dt.day
df["JOUR_SEMAINE"] = df["FL_DATE"].dt.dayofweek
df["WEEKEND"] = (df["JOUR_SEMAINE"] >= 5).astype(int)

df["HEURE_DEPART"] = df["CRS_DEP_TIME_MIN"] // 60

df["PERIODE_JOURNEE"] = pd.cut(
    df["HEURE_DEPART"],
    bins=[-1, 5, 11, 17, 23],
    labels=["Nuit", "Matin", "Apres_midi", "Soir"]
)

print(df[[
    "FL_DATE",
    "MOIS",
    "JOUR",
    "JOUR_SEMAINE",
    "WEEKEND",
    "HEURE_DEPART",
    "PERIODE_JOURNEE"
]].head(10))

print("Dimensions :", df.shape)
print("Valeurs manquantes :", df.isnull().sum().sum())
df.to_parquet("flights_temporel.parquet", index=False)
print("Fichier sauvegardé avec succès")