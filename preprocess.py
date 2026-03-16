import pandas as pd

df = pd.read_csv("student_depression_dataset.csv")

print(df.isna().sum())
print(df.duplicated().sum())
print(df.info())
print(df.describe(include='O'))

# mapararea variabilelor text la numeric sau binar
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
df['Have you ever had suicidal thoughts ?'] = df['Have you ever had suicidal thoughts ?'].map({'Yes': 1, 'No': 0})
df['Family History of Mental Illness'] = df['Family History of Mental Illness'].map({'Yes': 1, 'No': 0})

print(df['Degree'].unique())
mapping = {
    "B.Pharm": "Licenta",
    "BSc": "Licenta",
    "BA": "Licenta",
    "BCA": "Licenta",
    "B.Ed": "Licenta",
    "BHM": "Licenta",
    "B.Com": "Licenta",
    "B.Arch": "Licenta",
    "B.Tech": "Licenta",
    "BE": "Licenta",
    "BBA": "Licenta",
    "M.Tech": "Master",
    "M.Ed": "Master",
    "MSc": "Master",
    "M.Pharm": "Master",
    "MCA": "Master",
    "MA": "Master",
    "MBA": "Master",
    "M.Com": "Master",
    "ME": "Master",
    "MHM": "Master",
    "LLM": "Master",
    "MBBS": "Profesionala",
    "MD": "Profesionala",
    "LLB": "Profesionala",
    "PhD": "Doctorat",
    "'Class 12'": "Liceu",
    "Others": "Altele"
}
df['Degree'] = df['Degree'].map(mapping)
print(df['Degree'].head())
print(df['Degree'].value_counts())

df['Degree'] = df['Degree'].map({
    'Liceu': 0,
    'Licenta': 1,
    'Master': 2,
    'Doctorat': 3,
    'Profesionala': 4,
    'Altele': 5
})
print(df['Degree'].head())

df['Sleep Duration'] = df['Sleep Duration'].str.replace("'", "", regex=False)
df['Sleep Duration'] = df['Sleep Duration'].map({
    'Less than 5 hours': 0,
    '5-6 hours': 1,
    '7-8 hours': 2,
    'More than 8 hours': 3,
    'Others': 4
})
print(df['Sleep Duration'].head())

print(df['Dietary Habits'].unique())
df['Dietary Habits'] = df['Dietary Habits'].map({
    'Healthy': 3,
    'Moderate': 2,
    'Unhealthy': 1,
    'Others': 0
})
print(df['Dietary Habits'].head())

print(df['Financial Stress'].unique())
df['Financial Stress'] = df['Financial Stress'].str.replace("'", "", regex=False)
print(df['Financial Stress'].head())
df = df[df['Financial Stress'] != '?']
df['Financial Stress'] = df['Financial Stress'].astype(float)
print(df['Financial Stress'].unique())

print(df['Profession'].unique())
df['Profession'] = df['Profession'].str.replace("'", "", regex=False)
profession_mapping = {
    "Student": "Student",
    "Civil Engineer": "Inginerie",
    "Architect": "Inginerie",
    "UX/UI Designer": "Inginerie",
    "Digital Merketer": "Marketing",
    "Content Writer": "Marketing",
    "Educational Consultant": "Educatie",
    "Teacher": "Educatie",
    "Manager": "Afaceri",
    "Entrepreneur": "Afaceri",
    "Chef": "HORECA",
    "Doctor": "Medicina",
    "Pharmacist": "Medicina",
    "Lawyer": "Justitie"
}
df['Profession'] = df['Profession'].map(profession_mapping)
df['Profession_grouped'] = df['Profession'].astype('category').cat.codes

df.to_csv('processed_dataset.csv', index=False)