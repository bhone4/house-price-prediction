import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

print('='*60)
print(' ML MODEL TRAINING')
print('='*60)
print()

print("Load Data...")
data = pd.read_csv('california_housing.csv')
print(f'{len(data)} houses loaded')
print()

X = data.drop('Price',axis=1)
y = data['Price']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
print(f'Training:{len(X_train)} houses')
print(f'Testing:{len(X_test)} houses')
print()

model = LinearRegression()
print('Model created:Linear Regression')
print()

model.fit(X_train, y_train)
print('Model training complete!')
print()

print('Making predictions..')
y_pred = model.predict(X_test)
print('Predictions complete!')
print()

print('='*60)
print('MODEL PREFORMANCE')
print('='*60)

mse = mean_squared_error(y_test,y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test,y_pred)

print(f'Mean Squared Error:{mse:.4f}')
print(f'Root MSE:{rmse:.4f}')
print(f'R2 Score:{r2:.4f} ({r2*100:.2f}% accurate)')
print()

print('='*60)
print('SAMPLE PREDICTIONS:')
print('='*60)
# print(f'{'Predicted':<15}{'Actual':<15}{'Difference':<15}')
print('='*60)

for i in range(10):
    pred = y_pred[i]
    actual = y_test.iloc[i]
    diff = abs(pred - actual)
    print(f'${pred:<14.2} ${actual:<14.2} ${diff:<14.2f}')
print()
print('='*60)
print('PROJECT COMPLETE!')
print('='*60)    


