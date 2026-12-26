import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import(accuracy_score,classification_report,confusion_matrix)
import joblib

data = pd.read_csv("roadsafe_features.csv")

#features
x=data.drop("Severity",axis=1)
print(x.columns.tolist())
y=data["Severity"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)
model = DecisionTreeClassifier(class_weight='balanced', random_state=42)

model.fit(x_train,y_train)
prediction = model.predict(x_test)

print("accuracy_score : ",accuracy_score(y_test,prediction))
print("\n classification report :",classification_report(y_test,prediction,zero_division=0))
print("confusion matrix : ",confusion_matrix(y_test,prediction))

joblib.dump(model,"roadsafe_model.pkl")
print("model saved sucessfully")


