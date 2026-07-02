import matplotlib
import  numpy as np
import matplotlib.pyplot as plt
import  seaborn as sns
import pandas as pd
from pyexpat import features
from sklearn.ensemble import RandomForestClassifier

train_data = pd.read_csv("train.csv")
#print(train_data.head())
#print(train_data.groupby('Sex')['Survived'].mean())

print(train_data['Age'].median())
train_data['Age'] = train_data['Age'].fillna(train_data['Age'].median())

#print(train_data.info())

train_data['Sex'] = train_data['Sex'].map({'female':0,'male':1})
#print(train_data[['PassengerId','Pclass','Sex']].head())

features = ['Pclass','Sex','Age']
X = train_data[features]

y = train_data['Survived']

print("--- Our X Features Matrix ---")
#print(X.head())

model = RandomForestClassifier(random_state=1)
model.fit(X,y)

#print("Training model complete, The model has been learned from the data.")
test_data = pd.read_csv('test.csv')
test_data['Age'] = test_data['Age'].fillna(28)
test_data['Sex'] = test_data['Sex'].map({'female':0,'male':1})

X_test = test_data[['Pclass', 'Sex', 'Age']]
predictions = model.predict(X_test)

print('first 10 survival:0 dead,1 survive ')
print(predictions[:10])

output = pd.DataFrame({
'PassengerId': test_data['PassengerId'],
'Survived': predictions
})

output.to_csv("mytitanic.csv", index=False)
print("done first ml project hurray")
