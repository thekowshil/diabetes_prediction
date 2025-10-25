🩺 Diabettes Prediction Project

This project uses Machine Learning algorithms  to predict whether a person is likely to have diabetes based on medical attributes such as age, BMI, blood glucose level, and smoking history.

## 📊 Project Overview

The goal of this project is to analyze a diabetes dataset and build a model that can predict the presence of diabetes.  
It includes data preprocessing, visualization, feature encoding, and classification model training.

🧾 Dataset

The dataset used is "Diabettes.csv", which contains the following key features:

- `gender` – Male/Female  
- `age` – Age of the person  
- `hypertension` – 1 if the person has hypertension, 0 otherwise  
- `heart_disease` – 1 if the person has heart disease, 0 otherwise  
- `smoking_history` – Encoded numeric values representing smoking habits  
- `bmi` – Body Mass Index  
- `HbA1c_level` – Hemoglobin A1c level  
- `blood_glucose_level` – Blood glucose level  
- `diabetes` – Target variable (1 = diabetic, 0 = non-diabetic)

# Technologies Used

- Python  
- NumPy  
- Pandas  
- Matplotlib  
- Seaborn  
- Scikit-learn

# Steps Performed

1. Imported and cleaned the dataset.  
2. Handled missing and categorical values.  
3. Performed data visualization using Seaborn and           Matplotlib.  
4. Encoded gender and smoking history into numeric values.  
5. Split the dataset into training and testing sets.  
6. Scaled the features using `StandardScaler`.  
7. Trained a **Logistic Regression model**.  
8. Evaluated the model using:
   - Accuracy score
   - Confusion matrix
   - Classification report

# Model Performance

- The Logistic Regression  and other algorithms, models achieved high accuracy and balanced classification performance on test data.
- Visualization of the confusion matrix provides clear insight into prediction accuracy.
