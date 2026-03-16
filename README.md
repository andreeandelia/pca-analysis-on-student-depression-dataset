# Analiza componentelor principale pe Student Depression Dataset

Analiza exploratorie PCA aplicată pe un set de date despre depresia în rândul studenților. Repository-ul conține preprocesarea datelor, rularea PCA și exportul principalelor tabele necesare pentru interpretare.

## Overview

- dataset brut: `student_depression_dataset.csv`
- dataset procesat: `processed_dataset.csv`
- observații brute: `27901`
- observații după curățare: `27898`
- ținta `Depression` este folosită doar pentru interpretare, nu intră în PCA

## Workflow

```text
student_depression_dataset.csv
	  |
	  v
   preprocess.py
	  |
	  v
 processed_dataset.csv
	  |
	  v
  pca_analysis.py
	  |
	  +--> componente.csv
	  +--> loadings.csv
	  +--> corelatii_factoriale.csv
	  +--> comunalitati.csv
	  +--> cosinusuri.csv
	  +--> top6_corelatii_C1.csv
	  +--> top6_corelatii_C2.csv
	  +--> top6_corelatii_C3.csv
	  +--> tabel_C2_comunalitati.csv
```

## Structura Proiectului

```text
.
|-- preprocess.py
|-- pca_analysis.py
|-- utils.py
|-- student_depression_dataset.csv
|-- processed_dataset.csv
|-- componente.csv
|-- loadings.csv
|-- corelatii_factoriale.csv
|-- comunalitati.csv
|-- cosinusuri.csv
|-- top6_corelatii_C1.csv
|-- top6_corelatii_C2.csv
|-- top6_corelatii_C3.csv
`-- tabel_C2_comunalitati.csv
```

## Rolul scripturilor

### `preprocess.py`

- convertește variabile binare în cod numeric
- recodifică `Degree`, `Sleep Duration` și `Dietary Habits`
- curăță `Financial Stress` și elimină valorile invalide
- grupează profesiile și creează `Profession_grouped`
- salvează rezultatul în `processed_dataset.csv`

### `pca_analysis.py`

- încarcă datele procesate și completează valorile lipsă
- standardizează 15 variabile explicative
- aplică PCA cu `scikit-learn`
- exportă scoruri, loadings, corelații factoriale, comunalități și cosinusuri
- estimează numărul de componente relevante prin Kaiser, Cattell și pragul de 80%
- compară scorurile pe `C2` între grupurile cu și fără depresie
- afișează grafice pentru interpretare

## Variabile utilizate în PCA

`Gender`, `Age`, `Academic Pressure`, `Work Pressure`, `CGPA`, `Study Satisfaction`, `Job Satisfaction`, `Sleep Duration`, `Dietary Habits`, `Degree`, `Have you ever had suicidal thoughts ?`, `Work/Study Hours`, `Financial Stress`, `Family History of Mental Illness`, `Profession_grouped`

## Requirements

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

## Run

```bash
python preprocess.py
python pca_analysis.py
```

Dacă fișierul procesat există deja și nu vrei să refaci curățarea:

```bash
python pca_analysis.py
```

## Outputs

| File                        | Description                                                |
| --------------------------- | ---------------------------------------------------------- |
| `componente.csv`            | scorurile observațiilor pe componentele principale         |
| `loadings.csv`              | contribuția variabilelor inițiale la componente            |
| `corelatii_factoriale.csv`  | corelații între variabilele originale și componente        |
| `comunalitati.csv`          | varianta explicată cumulativ pentru fiecare variabilă      |
| `cosinusuri.csv`            | calitatea reprezentării observațiilor în spațiul factorial |
| `top6_corelatii_C1.csv`     | top 6 variabile corelate cu `C1`                           |
| `top6_corelatii_C2.csv`     | top 6 variabile corelate cu `C2`                           |
| `top6_corelatii_C3.csv`     | top 6 variabile corelate cu `C3`                           |
| `tabel_C2_comunalitati.csv` | corelații pe `C2` plus comunalitate până la `C6`           |

## Grafice

- scree plot
- cumulative explained variance
- heatmap pentru corelații factoriale
- heatmap pentru comunalități
- cercul corelațiilor pentru `(C1, C2)` și `(C1, C3)`
- scatter plot pentru scoruri, colorat după `Depression`
- boxplot pentru scorurile `C2`

## Notes

- scripturile trebuie rulate din directorul proiectului
- graficele sunt afișate interactiv prin `matplotlib`
- proiectul este orientat spre analiză și interpretare, nu spre predicție
