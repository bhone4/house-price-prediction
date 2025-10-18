import pandas as pd

print('='*50)
print('DATA EXPLORATION')
print('='*50)
print()

data = pd.read_csv('california_housing.csv')
print('Data Load')
print()

print(f'    - Rows:{len(data)}')
print(f'    - Columns:{len(data.columns)}')
print()

print('Column:')
for i, col in enumerate(data.columns,1):
    print(f'    {i}. {col}')
print()

print('First 5 Rows:')
print(data.head())
print()

print('Statistics:')
print(data.describe())
print()

print('='*50)
print('EXPLORATION COMPLETE!')
print('='*50)