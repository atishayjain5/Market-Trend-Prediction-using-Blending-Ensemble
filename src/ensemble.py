import warnings
warnings.filterwarnings('ignore')
warnings.simplefilter(action='ignore',category= FutureWarning)

import pandas as pd
import numpy as np
np.random.seed(42)
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import zscore
from minisom import MiniSom
import itertools

from quantmod.markets import getData, getTicker
from quantmod.timeseries import *
from quantmod.indicators import *
from ta.volatility import BollingerBands, AverageTrueRange
from ta.trend import ADXIndicator
from ta.momentum import RSIIndicator, StochasticOscillator, WilliamsRIndicator

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV, TimeSeriesSplit, cross_val_score, GridSearchCV
from sklearn.feature_selection import RFE, SelectFromModel, mutual_info_classif
from sklearn.metrics import accuracy_score, auc, roc_curve, RocCurveDisplay, classification_report, ConfusionMatrixDisplay, confusion_matrix, precision_score, recall_score, f1_score, make_scorer
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, ElasticNet
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier, StackingClassifier, ExtraTreesClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
import xgboost as xgb
from xgboost import XGBClassifier
import shap
from statsmodels.stats.outliers_influence import variance_inflation_factor

class Ensemble:
    def __init__(self,X,y,y_test,basemodels,testsize):
        self.X =X
        self.y = y
        self.y_test = y_test
        self.models = basemodels
        self.testsize = testsize
    def get_accuracy(self,y_pred):
        score = accuracy_score(self.y_test, y_pred)
        print(f'Classifier Accuracy: {score*100:.4}')
    def plot_confusion_matrix(self,y_pred):
        ConfusionMatrixDisplay.from_predictions(self.y_test,y_pred,cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.show()
    def plot_roc(self,y_prob):
        RocCurveDisplay.from_predictions(self.y_test,y_prob)
        plt.plot([0,1],[0,1], linestyle = '--', label = "Random 50:50")
        plt.legend()
        plt.title("AUC ROC Curve \n")
        plt.show()
    def get_classification_report(self,y_pred):
        print("Classification Report:")
        print(classification_report(self.y_test, y_pred))

class BlendingEnsemble(Ensemble):
    def __init__(self,X_train, X_val, X_test,y_train, y_val, y_test, basemodels, metamodel):
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        self.models = basemodels
        self.metamodel = metamodel

    def fit_ensemble(self, feature_sets_dict = None):
        meta_X = []
        for name, model in self.models:
            features = feature_sets_dict.get(name,self.X_train.columns.tolist())
            model.fit(self.X_train[features], self.y_train)
            yhat_val = model.predict_proba(self.X_val[features])[:,1]
            meta_X.append(yhat_val)
        meta_X = np.column_stack(meta_X)
        self.metamodel.fit(meta_X,self.y_val)
        return self.predict_ensemble(feature_sets_dict)

    def predict_ensemble(self, feature_sets_dict= None):
        meta_X_test =[]
        for name, model in self.models:
            features = feature_sets_dict.get(name, self.X_test.columns.tolist())

            yhat_test = model.predict_proba(self.X_test[features])[:,1]
            meta_X_test.append(yhat_test)

        meta_X_test = np.column_stack(meta_X_test)
        self.meta_X_test = meta_X_test

        y_pred = self.metamodel.predict(meta_X_test)
        y_prob = self.metamodel.predict_proba(meta_X_test)[:,1]

        return y_pred, y_prob

    











            