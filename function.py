from cmath import inf
import re
import matplotlib.pyplot as plt;
import numpy as np;
from sklearn import svm;
import tensorflow as tf;
from sklearn.inspection import DecisionBoundaryDisplay;
from sklearn.metrics import mean_squared_error;
from svm import svmTrain;

def pause(arg='Press enter to continue\n'):
    input(arg);

def processLabel(row):
    if(row['Status']=='No'):
        row['Status'] = 0;
    else:
        row['Status'] = 1;
    
    return row['Status'];

def plotData(X, y):
    plt.scatter(X[:,0], X[:,1], c=y);
    plt.xlabel("X1(Physical Health)");
    plt.ylabel("X2(Mental Health)");


def gaussianKernel(x1, x2, sigma):
    x1 = tf.reshape(x1, [x1.shape[0]*x1.shape[1],1]);
    x2 = tf.reshape(x2, [x2.shape[0]*x2.shape[1],1]);

    sim = np.exp(-np.sum(np.square(x1-x2))/(2*np.square(sigma)));
    
    return sim;

def selectParams(X, y, Xval, yval):
    possible_c = np.array([0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]);
    lowestError = inf;

    for i in range(0, possible_c.shape[0]):
        current_c = possible_c[i];
        clf = svmTrain(X, y, current_c, 'RBFkernel'); plt.clf(); plt.cla();
        predictions = clf.predict(Xval);
        current_error = mean_squared_error(yval, predictions);
        if(current_error < lowestError):
            lowestError = current_error;
            C = current_c;
    
    return C;
        
    