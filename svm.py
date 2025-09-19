import matplotlib.pyplot as plt;
import numpy as np;
from sklearn import svm;
from sklearn.inspection import DecisionBoundaryDisplay;

def svmTrain(X, y, c, type):
    n = X.shape[1];
    if (type=='linearKernel'):
        clf = svm.LinearSVC(C=c, loss='squared_hinge', random_state=20);
        clf = clf.fit(X,y);
        decision_functions = clf.decision_function(X);
        support_vector_indices = np.where(np.abs(decision_functions) <= 1e-3)[0];
        support_vectors = X[support_vector_indices];
        
        if n <= 2:
            plt.scatter(X[:,0], X[:,1], c=y);
            ax = plt.gca();
            DecisionBoundaryDisplay.from_estimator(
                clf, 
                X, 
                ax=ax, 
                grid_resolution=50,
                plot_method='contour', 
                colors='k',
                levels=[-1,0,1],
                alpha=1,
                linestyles=["--", "-", "--"]
            );
            plt.scatter(
                support_vectors[:,0],
                support_vectors[:,1],
                s=100,
                linewidth=1,
                facecolors='none',
                edgecolors='k'
            );
            plt.title("C = "+ str(c));
            #plt.show();
        return clf;
    elif (type=='RBFkernel'):
        clf = svm.SVC(C=c, kernel='rbf');
        clf = clf.fit(X,y);
        decision_functions = clf.decision_function(X);
        support_vector_indices = np.where(np.abs(decision_functions) <= 1e-3)[0];
        support_vectors = X[support_vector_indices];

        if n <= 2:
            plt.scatter(X[:,0], X[:,1], c=y);
            ax = plt.gca();
            DecisionBoundaryDisplay.from_estimator(
                 clf,
                 X,
                ax=ax,
                grid_resolution=50,
                plot_method='contour', 
                colors='k',
                levels=[-1,0,1],
                alpha=1,
                linestyles=["--", "-", "--"]
            );
            plt.scatter(
                support_vectors[:,0],
                support_vectors[:,1],
                s=100,
                linewidth=1,
                facecolors='none',
                edgecolors='k'
            );
            plt.title("C = " + str(c));
            #plt.show();
        return clf;

def svmPredict(model, X):
    p = model.predict(X);
    return p;