# importing  python libraries which are needed
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# file importing
df=pd.read_csv("/content/Diabettes.csv.zip")
df
# checking the dataset information
df.info()
# checking the null values
df.isnull()
#finding the mode in the smoking history column
df["smoking_history"].mode()
# replacing the some string items as int items in the smoking histroy column
df["smoking_history"]=df["smoking_history"].map({"never":0,"current":2,"ever":3,"former":4,"No Info":None})
df["smoking_history"].mode()
df["smoking_history"]=df["smoking_history"].fillna(df["smoking_history"].mean())
df.describe()
df["gender"]=df["gender"].map({"Female":0,"Male":1})
df.isnull().sum()
df["gender"].fillna(1,inplace=True)
df.isnull().sum()
sns.countplot(data=df,x="gender")
sns.countplot(data=df,x="diabetes",hue="gender")
#correlation plot of independent variables
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(),annot=True,fmt='.3f',cmap="YlGnBu")
plt.title("correlation heatmap")
plt.show()
#exploring age and target variables

plt.figure(figsize=(10,8))
#ploting density function graph of age and target variables
kde=sns.kdeplot(df["gender"][df["diabetes"]==1],color="Red",shade=True)
kde=sns.kdeplot(df["gender"][df["diabetes"]==0],color="Blue",shade=True)
kde.set_xlabel("gender")
kde.set_ylabel("density")
kde.legend(["diabetes","no diabetes"])
plt.title("density plot of gender and diabetes")
plt.show()
#exploring blood glucose level and target variable
plt.figure(figsize=(10,8))
sns.violinplot(data=df,x="diabetes",y="blood_glucose_level",split=True,inner="quart")
plt.title("violin plot of age and diabetes")
plt.show()
df.head(20)
df.tail(20)
#splitting the depndent and independent variables
X=df.drop("diabetes",axis=1)
Y=df["diabetes"]

X
Y
#spliting the data into train and the testing the ddaata
from sklearn.model_selection import train_test_split

#spliting the data into train and the testing the ddaata
from sklearn.model_selection import train_test_split


#training and testing the dataset
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.33,random_state=4)

X_train
from sklearn.neighbors import KNeighborsClassifier

training_accuracy=[]
test_accuracy=[]

for n_neighbors in range(1,11):
  knn=KNeighborsClassifier(n_neighbors=n_neighbors)
  knn.fit(X_train,Y_train)
  # checking the accuracy
  training_accuracy.append(knn.score(X_train,Y_train))
  test_accuracy.append(knn.score(X_train,Y_train))
  
plt.plot(range(1,11),training_accuracy,label="Training_accuracy")
plt.plot(range(1,11),test_accuracy,label="Testing_accuracy")
plt.ylabel("Accuracy")
plt.xlabel("n_neighbors")
plt.legend()
plt.show()

knn=KNeighborsClassifier(n_neighbors=n_neighbors)
knn.fit(X_train,Y_train)
print(knn.score(X_train,Y_train),":Training accuracy")
print(knn.score(X_test,Y_test),":Testing acvuracy")


#by using decision tree  finding the accuracy
from sklearn.tree import DecisionTreeClassifier
dt=DecisionTreeClassifier(random_state=0)
dt.fit(X_train,Y_train)
print(dt.score(X_train,Y_train),":Training accuracy")
print(dt.score(X_test,Y_test),":Testing acvuracy")


#checking weather depth effecting the accuracy or not
dt1=DecisionTreeClassifier(random_state=0,max_depth=4)
dt1.fit(X_train,Y_train)
print(dt1.score(X_train,Y_train),":Training accuracy")
print(dt1.score(X_test,Y_test),":Testing acvuracy")

#by mutlilayer classification
from sklearn.neural_network import MLPClassifier
mlp=MLPClassifier(random_state=42,max_iter=500)
mlp.fit(X_train,Y_train)
print(mlp.score(X_train,Y_train),":Training accuracy")
print(mlp.score(X_test,Y_test),":Testing acvuracy")

from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X__Train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.fit_transform(X_test)

mlp1=MLPClassifier(random_state=4,max_iter=500)
mlp1.fit(X__Train_scaled,Y_train)
print(mlp1.score(X__Train_scaled,Y_train),":Training accuracy")
print(mlp1.score(X_test_scaled,Y_test),":Testing acvuracy")



