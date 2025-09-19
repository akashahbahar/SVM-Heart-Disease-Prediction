import pandas as pd;
import numpy as np;
import tensorflow as tf;
import matplotlib.pyplot as plt;
from function import gaussianKernel, pause, plotData, processLabel, selectParams, svmTrain;
import preprocessData as pre
from svm import svmPredict;
from sklearn.metrics import accuracy_score;
from preprocessData import preprocessData, saveTo;
import pickle

print("Loading and visualizing data...");
data = pd.read_csv('heart_2020_cleaned.csv');
'''result_dummies = preprocessData(data['HeartDisease'], column="No"); 
saveTo(result_dummies);

smoking_dummies = preprocessData(data['Smoking'], column="No"); 
saveTo(smoking_dummies, "temp2.csv");

alcohol_dummies = preprocessData(data['AlcoholDrinking'], column="No"); 
saveTo(alcohol_dummies, "temp3.csv");

stroke_dummies = preprocessData(data['Stroke'], column="No"); 
saveTo(stroke_dummies, "temp4.csv");

diff_dummies = preprocessData(data['DiffWalking'], column="No"); 
saveTo(diff_dummies, "temp5.csv");

gender_dummies = preprocessData(data['Sex'], column="Female"); 
saveTo(gender_dummies, "temp6.csv");

age_dummies = preprocessData(data['AgeCategory'], column="80 or older"); 
saveTo(age_dummies, "temp7.csv");

diabetic_dummies = preprocessData(data['Diabetic'], column="No, borderline diabetes"); 
saveTo(diabetic_dummies, "temp8.csv");

physical_dummies = preprocessData(data['PhysicalActivity'], column="No"); 
saveTo(physical_dummies, "temp9.csv");

genhealth_dummies = preprocessData(data['GenHealth'], column="Fair"); 
saveTo(genhealth_dummies, "temp10.csv");

asthma_dummies = preprocessData(data['Asthma'], column="No"); 
saveTo(asthma_dummies, "temp11.csv");

kidney_dummies = preprocessData(data['KidneyDisease'], column="No"); 
saveTo(kidney_dummies, "temp12.csv");

skin_dummies = preprocessData(data['SkinCancer'], column="No"); 
saveTo(skin_dummies, "temp13.csv");'''

data = data.iloc[0:319796];

#print(data.head(100));
#pause();

X = data.iloc[0:159898,1:].to_numpy();
y = data.iloc[0:159898,0].to_numpy();
Xval = data.iloc[159898:,1:].to_numpy();
yval = data.iloc[159898:,0].to_numpy();
print("X = ", str(X.shape));
print("y = ", str(y.shape));
print("Xval = ", str(Xval.shape));
print("yval = ", str(yval.shape));
pause('Data loaded\n');

print("Visualizing data...");
#plotData(X, y);
#plt.show();
#plt.bar(X[:,8], y);
#plt.show();

print("Training SVM...");
C = 10000;
model = svmTrain(X,tf.reshape(y, [y.shape[0],]).numpy(), C, "RBFkernel");
with open('svm_model.pkl', 'wb') as f:
    pickle.dump(model, f)
plt.show();
pause();

print("Predicting data...");
p = svmPredict(model, X);
pval = svmPredict(model, Xval);
pause();

print("Compute accuracy...");
train_accuracy = accuracy_score(y, p, normalize=True);
test_accuracy = accuracy_score(yval, pval, normalize=True);
print(f"Train accuracy = {train_accuracy*100} %");
print(f"Test accuracy = {test_accuracy*100} %");

prandom = model.predict(np.array(X[np.where(y==1)]));
prandom2 = model.predict(np.array(X[np.where(y==0)]));
prandom3 = model.predict(np.array(X));
print("Total predict have cancer = ", str(np.sum(prandom3, axis=0)));
print("Total true predict have cancer = ", str(np.sum(prandom, axis=0)));
print("Total false predict have cancer = ", str(np.sum(prandom2, axis=0)));
print("Total have cancer = ", str(X[np.where(y==1)].shape[0]));