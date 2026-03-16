import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import *
from sklearn.decomposition import PCA

# citire date
t = pd.read_csv("processed_dataset.csv")
nan_replace(t)

# variabile folosite in pca
variabile_observate = [
    "Gender", "Age", "Academic Pressure", "Work Pressure", "CGPA", "Study Satisfaction",
    "Job Satisfaction", "Sleep Duration", "Dietary Habits", "Degree", "Have you ever had suicidal thoughts ?",
    "Work/Study Hours", "Financial Stress", "Family History of Mental Illness", "Profession_grouped"
]

# numele variabilei tinta (folosita doar pentru interpretare, nu intra in pca)
y_name = "Depression"

# extrag matricea initiala x (toate variabilele explicative ca float)
x_orig = t[variabile_observate].astype(float)

# standardizare (scor z) pe coloane: (x - medie) / deviatie standard
x = (x_orig - x_orig.mean(axis=0)) / x_orig.std(axis=0)

# dimensiuni: n observatii (studenti), m variabile
n, m = x.shape

# initializare model pca
pca = PCA()
pca.fit(x)

alpha = pca.explained_variance_  # valorile proprii, adica varianta explicata de fiecare componenta
a = pca.components_.T  # vectorii proprii/loadings, loadings arata directia si contributia variabilelor la fiecare component

c = pca.transform(x)  # componentele principale rezultate in urma pca, dupa formula: c = x @ a

# etichete pentru componente
labels = ["C" + str(i + 1) for i in range(len(alpha))]

print(f"Dimensiuni: n={n}, m={m}")
print(f"alpha:", alpha)

# procentul de varianta explicata de primele doua componente arata cat de mult comprima pca
print(f"Varianta explicata PC1/PC2 (%):", (alpha[0] / alpha.sum()) * 100, (alpha[1] / alpha.sum()) * 100)

# export componente / loadings
componente_df = to_dataframe(c, t.index, labels, "componente.csv")
loadings_df = to_dataframe(a, variabile_observate, labels, "loadings.csv")

# grafice: scree plot si varianta cumulativa
scree_plot(alpha)
cumulative_variance_plot(alpha)

# determinare nr componente: Kaiser / Cattell / procent 80%
# Kaiser: pastreaza componentele cu alpha > 1 (mai mult decat varianta unei variabile standardizate)
conditie_kaiser = np.where(alpha > 1)[0]
nr_comp_s_kaiser = len(conditie_kaiser)
print("Componente principale semnificative conform criteriului Kaiser: ", nr_comp_s_kaiser)

# Cattell: cauta prima cotitura prin diferente de ordin 2
# daca cotitura apare devreme, sugereaza o componenta dominanta
eps = alpha[0: (m - 1)] - alpha[1: m]  # diferenta dintre valori proprii consecutive
sigma = eps[0: (m - 2)] - eps[1: len(eps)]  # diferenta de ordin 2 - panta graficului
indici_negativi = (sigma < 0)
print("Indici Cattell:", indici_negativi)

if any(indici_negativi):
    nr_comp_s_cattell = np.where(indici_negativi)[0][0] + 1
else:
    nr_comp_s_cattell = None
print("Componente principale semnificative conform criteriului Cattell: ", nr_comp_s_cattell)

# procent de acoperire: numarul minim de componente care depasesc 80% din varianta totala
ponderi = np.cumsum(alpha / sum(alpha))
nr_comp_s_procent = np.where(ponderi > 0.8)[0][0] + 1
print("Componente principale semnificative conform criteriului procent de acoperire: ", nr_comp_s_procent)

# corelatii X vs C (cercul corelatiilor)
corr = np.corrcoef(x, c, rowvar=False)
r_x_c = corr[:m, m:]
r_x_c_df = to_dataframe(r_x_c, variabile_observate, labels, "corelatii_factoriale.csv")

# heatmap pentru corelatii factoriale
corelograma(r_x_c_df, titlu="Corelatii factoriale (X vs C)")

# cercul corelatiilor pentru (C1, C2) si (C1, C3)
# variabilele aproape de cerc sunt bine reprezentate de plan; semnul arata directia relatiei
plot_corelatii(r_x_c_df, "C1", "C2", titlu="Cercul corelatiilor (C1, C2)")
plot_corelatii(r_x_c_df, "C1", "C3", titlu="Cercul corelatiilor (C1, C3)")

# comunalitati: in ce masura varianta din variabilele initiale este pastrata/surprinsa de componentele principale
r_patrat = r_x_c ** 2
comunalitati = np.cumsum(r_patrat, axis=1)
comunalitati_df = to_dataframe(comunalitati, variabile_observate, labels, "comunalitati.csv")
corelograma(comunalitati_df, vmin=0, titlu="Comunalitati")

# cosinusuri: calitatea reprezentarii unui student prin componente
c_patrat = c ** 2
sume = c_patrat.sum(axis=1, keepdims=True)
cosin = c_patrat / sume
cosin_df = to_dataframe(cosin, t.index, labels, "cosinusuri.csv")

# plot scoruri pe componente + hue = Depression
scores_plot_df = componente_df[["C1", "C2", "C3"]].copy()
scores_plot_df[y_name] = t[y_name].astype(int).values

plot_scores(scores_plot_df, "C1", "C2", hue=y_name, titlu="Scoruri pe (C1, C2) colorate dupa Depression", sample=5000)


# analiza interpretativa: diferente pe C2 intre Depression=0/1
def cohens_d(x0, x1):
    n0, n1 = len(x0), len(x1)
    s0, s1 = x0.std(ddof=1), x1.std(ddof=1)
    sp = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2))
    return (x1.mean() - x0.mean()) / sp


c2_0 = scores_plot_df.loc[scores_plot_df[y_name] == 0, "C2"]
c2_1 = scores_plot_df.loc[scores_plot_df[y_name] == 1, "C2"]

d = cohens_d(c2_0, c2_1)

# semnul lui d depinde de ordinea grupurilor; magnitudinea arata cat de mare e separarea
print(f"Media C2 (Dep=0): {c2_0.mean():.3f}")
print(f"Media C2 (Dep=1): {c2_1.mean():.3f}")
print(f"Cohen d pe C2: {d:.2f}")

# boxplot pentru scorurile C2 pe cele doua grupuri
plt.figure(figsize=(6, 4))
plt.boxplot([c2_0, c2_1], labels=["Dep=0", "Dep=1"], showfliers=False)
plt.title("Diferente pe C2 intre grupuri (Depression)")
plt.ylabel("Scor C2")
plt.tight_layout()
plt.show()

# top corelatii pe C2 (dupa |r|)
top6_c2 = r_x_c_df["C2"].abs().sort_values(ascending=False).head(6).index
tabel_c2 = r_x_c_df.loc[top6_c2, ["C2"]].sort_values("C2", ascending=False)

print("\nTop 6 variabile pe C2 (corelații factoriale):")
print(tabel_c2)

tabel_c2.to_csv("top6_corelatii_C2.csv")

# comunalitate pana la 6 componente (solutia Kaiser)
# comunalitati_df are coloane C1..Cm cu cumul
comun_6 = comunalitati_df["C6"]

tabel_c2_articol = pd.DataFrame({
    "r(X, C2)": r_x_c_df.loc[top6_c2, "C2"],
    "Comunalitate (C1..C6)": comun_6.loc[top6_c2]
}).sort_values("r(X, C2)", ascending=False)

print("\nTabel (C2 + comunalitate până la C6):")
print(tabel_c2_articol)

tabel_c2_articol.to_csv("tabel_C2_comunalitati.csv")

# top corelatii pe C1 (dupa |r|)
top6_c1 = r_x_c_df["C1"].abs().sort_values(ascending=False).head(6).index
tabel_c1 = r_x_c_df.loc[top6_c1, ["C1"]].sort_values("C1", ascending=False)

print("\nTop 6 variabile pe C1 (corelații factoriale):")
print(tabel_c1)

tabel_c1.to_csv("top6_corelatii_C1.csv")

# top corelatii pe C3 (dupa |r|)
top6_c3 = r_x_c_df["C3"].abs().sort_values(ascending=False).head(6).index
tabel_c3 = r_x_c_df.loc[top6_c3, ["C3"]].sort_values("C3", ascending=False)

print("\nTop 6 variabile pe C3 (corelații factoriale):")
print(tabel_c3)

tabel_c3.to_csv("top6_corelatii_C3.csv")
