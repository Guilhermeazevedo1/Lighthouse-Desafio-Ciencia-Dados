import pandas as pd

df = pd.read_csv('/home/ubuntu/upload/desafio_indicium_imdb.csv')

print('Informações básicas do DataFrame:')
print(df.info())

print('\nPrimeiras 5 linhas do DataFrame:')
print(df.head())

print('\nEstatísticas descritivas do DataFrame:')
print(df.describe(include='all'))

print('\nVerificando valores nulos:')
print(df.isnull().sum())

print('\nVerificando valores únicos em colunas categóricas:')
for col in ['Released_Year', 'Certificate', 'Genre', 'Director', 'Star1', 'Star2', 'Star3', 'Star4']:
    if col in df.columns:
        print(f'\nColuna {col}:')
        print(df[col].value_counts())


