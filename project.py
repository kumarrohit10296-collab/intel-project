import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

data = pd.read_csv("Admission_Predict.csv")

if 'Serial No.' in data.columns:
    data = data.drop(['Serial No.'], axis=1)

data['Admit'] = data['Chance of Admit '].apply(lambda x: 1 if x >= 0.75 else 0)
data = data.drop(['Chance of Admit '], axis=1)

plt.figure(figsize=(10, 6))
sns.heatmap(data.corr(), annot=True, cmap="Blues")
plt.show()

plt.scatter(data['CGPA'], data['Admit'])
plt.xlabel("CGPA")
plt.ylabel("Admission")
plt.show()

X = data.drop(['Admit'], axis=1)
y = data['Admit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

log_model = LogisticRegression()
log_model.fit(X_train, y_train)
log_pred = log_model.predict(X_test)
print("Logistic Regression Accuracy:", accuracy_score(y_test, log_pred))
print(classification_report(y_test, log_pred))

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)
knn_pred = knn_model.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, knn_pred))
print(classification_report(y_test, knn_pred))

rf_model = RandomForestClassifier(n_estimators=200, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
print("Random Forest Accuracy:", accuracy_score(y_test, rf_pred))
print(classification_report(y_test, rf_pred))

features = X.columns
importances = rf_model.feature_importances_

plt.figure(figsize=(10, 5))
sns.barplot(x=importances, y=features)
plt.show()

def predict_admission(gre, toefl, rating, sop, lor, cgpa, research):
    input_data = np.array([[gre, toefl, rating, sop, lor, cgpa, research]])
    scaled = scaler.transform(input_data)
    prediction = rf_model.predict(scaled)[0]
    return "High Chance of Admission" if prediction == 1 else "Low Chance of Admission"

print(predict_admission(330, 115, 4, 4.5, 4.5, 9.2, 1))
