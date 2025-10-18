from sklearn.datasets import fetch_california_housing
import pandas as pd

print('California Housing Data download')
housing = fetch_california_housing()

data = pd.DataFrame(housing.data,columns=housing.feature_names)
data['Price'] = housing.target
data.to_csv('california_housing.csv',index=False)
print(f'Download Done!')
print(f'Total houses:{len(data)}')
print(f'Features:{len(data.columns)-1}')
print()
print('First 5 Rows:')
print(data.head())

