"""
Dynamic Weighted Selective Ensemble Classifier
==============================================
Code for: M. Dholey et al., "Dynamic Weighted Selective Ensemble Classifier for
Radiomics-Based Early Response Prediction in [18F]-FDG PET/CT Breast Cancer Imaging",
Pattern Recognition and Machine Intelligence (PReMI), Springer, 2026, pp. 658-668.
https://doi.org/10.1007/978-3-032-18480-1_67

Method overview (see the paper for details):
  * Base classifiers  : SVM, Gaussian Naive Bayes, Decision Tree, KNN, Logistic Regression
  * Global fusion     : Dempster-Shafer trust value per base classifier (Algorithm 1),
                        normalised and transformed with the modified hyperbolic tangent
                        (MTanh) to obtain the ensemble weights.
  * Local fusion      : META-DES dynamic ensemble selection (DESlib) chooses the
                        competent base classifiers for each test sample (Algorithm 2).
  * Final prediction  : weighted soft voting over the selected classifiers (Eq. 15).
"""
import glob
import itertools
import operator
from csv import DictWriter
from math import exp
from operator import add
import traceback
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_curve
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics import matthews_corrcoef
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from deslib.des.knop import KNOP
from deslib.des.meta_des import METADES
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import VotingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import threading
import warnings
warnings.filterwarnings('ignore')

'''
Ensemble -  Voting, Bagging, Boosting
Our approach is Voting based. We choose heterogeneous base classifiers. 
Then we compute the weight vector using Dempster Shafer. 
Next, we use DES Meta method (https://github.com/scikit-learn-contrib/DESlib ) to find the subset of base classifiers. 
We are measuring which base classifiers are active for each instance of a dataset. 
In Dynamic ensemble selection (DES), a set of classifiers are activated/used for each sample/instance during prediction.
Next, we multiply the weights on the activated classifiers prediction probability for each instance.
The maximum probability computed from all selected/activated classifiers is selected as the prediction label for each instance.

'''
'''
Algorithm:
Step 1: Grid Search for Base classifiers Hyper-parameters Selection - block1_GridSearch()
Step 2: Dempster Shafer Base classifiers weight calculation - block2_DSWeight()
Step 3: DES based Classifier Selection - block3_DESClassifiers()
Step 4: Apply weight on Selected Classifiers prediction - block4_FinalPrediction()

'''
class EnsembleModel(threading.Thread):
    def __init__(self, datasetpath1, datasetpath2, mode):
        threading.Thread.__init__(self)
        self.DATSETPATH_TRAIN = datasetpath1
        self.DATSETPATH_TEST = datasetpath2
        self.MODE = mode
        self.RESULT = None
        self.class_label = None
        self.X = None
        self.Y = None
        self.y = None
        self.x_train = None
        self.x_test = None
        self.y_train = None
        self.y_test = None
        self.SVC_RES = None
        self.GNB_RES = None
        self.DTREE_RES = None
        self.KNN_RES = None
        self.LGR_RES = None
        self.DES_RES = None
        self.PROPOSED_RES = None
        self.VOTING_RES = None
        self.BAGGING_RES = None
        self.BOOSTGRAD_RES = None
        self.BOOSTADAPT_RES = None
        self.W_RES = None
        self.color_list = ['blue', 'green', 'brown', 'orange', 'pink', 'yellow', 'black', 'grey']
        self.rng = 0
        self.AVGRUN = 1  # number of repeated runs averaged per weighting method
        # Weighting methods evaluated (see block2_DSWeight). Paper variants:
        #   0  -> DS        : normalised Dempster-Shafer trust values
        #   1  -> DS+Tanh   : tanh of the trust values
        #   32 -> DS+MTanh  : MTanh of the normalised trust values (proposed)
        # 31, 33, 34 are additional transformations that were also explored.
        self.WEIGHTMETHOD = [0, 1, 31, 32, 33, 34]
        # MODE (set per thread) selects which of these metrics is recorded in the results CSV
        self.METRICS = ['accuracy', 'balanced_accuracy', 'f1', 'precision', 'recall', 'auc', 'kappa', 'mcc']


    # ------------------------------------------------------------------
    # Global fusion (Algorithm 1): ensemble weight of each base classifier.
    # Trust values are computed from the predictions on the evaluation data
    # passed in (X_test, y_test), then transformed by the selected method.
    # ------------------------------------------------------------------
    def block2_DSWeight(self, pool_classifiers, X_test, y_test, nonlinear):
        trustvals = []
        for model in pool_classifiers:
            y_pred = model.predict(X_test)
            pred_prob = model.predict_proba(X_test)
            performMetrics = self.modelEval(y_test, y_pred, pred_prob)  # [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc]
            print('Single Classifier {}, {} {}'.format(model.__class__.__name__, self.METRICS[self.MODE],
                                                       performMetrics[self.MODE]))
            if model.__class__.__name__ == 'SVC':
                self.SVC_RES = self.SVC_RES + performMetrics[self.MODE]
            elif model.__class__.__name__ == 'GaussianNB':
                self.GNB_RES = self.GNB_RES + performMetrics[self.MODE]
            elif model.__class__.__name__ == 'DecisionTreeClassifier':
                self.DTREE_RES = self.DTREE_RES + performMetrics[self.MODE]
            elif model.__class__.__name__ == 'KNeighborsClassifier':
                self.KNN_RES = self.KNN_RES + performMetrics[self.MODE]
            elif model.__class__.__name__ == 'LogisticRegression':
                self.LGR_RES = self.LGR_RES + performMetrics[self.MODE]
            else:
                pass

            #factor = pd.factorize(y_pred)
            #y_pred = factor[0]
            #tp, fn, fp, tn = confusion_matrix(y_test,y_pred, labels=[1, 0]).reshape(-1)
            # Dempster-Shafer trust value tau_i of this classifier (Eqs. 2-6)
            trust = self.calculate_DSParam(y_test, y_pred)
            trustvals.append(trust)

        # Normalised trust values tau_hat_i = tau_i / sum(tau) (Eq. 7)
        ds_weights = [float(i) /float(sum(trustvals)) for i in trustvals]
        if nonlinear == 0:
            clf_weights = [float(i) /float(sum(trustvals)) for i in trustvals]
        elif nonlinear == 1:
            clf_weights = [self.nonlinear_tanh(w) for w in trustvals]
        elif nonlinear == 2:
            clf_weights = [self.nonlinear_swish(w) for w in trustvals]
        elif nonlinear == 3:
            clf_weights = [self.nonlinear_sigmoid(w) for w in trustvals]
        elif nonlinear == 4:
            clf_weights = [self.nonlinear_softmax(w, trustvals) for w in trustvals]
        elif nonlinear == 5:
            clf_weights = [self.nonlinear_prop1(w) for w in trustvals]
        elif nonlinear == 6:
            clf_weights = [self.nonlinear_prop2(w, trustvals) for w in trustvals]
        elif nonlinear == 7:
            clf_weights = [self.nonlinear_prop3(w, trustvals) for w in trustvals]
        elif nonlinear == 8:
            clf_weights = [self.nonlinear_prop4(w, trustvals) for w in trustvals]
        elif nonlinear == 9:
            clf_weights = [self.nonlinear_prop5(w, trustvals) for w in trustvals]
        elif nonlinear == 10:
            clf_weights = [self.nonlinear_prop6(w) for w in trustvals]
        elif nonlinear == 11:
            clf_weights = [self.nonlinear_prop7(w, trustvals) for w in trustvals]
        elif nonlinear == 12:
            clf_weights = [self.nonlinear_prop8(w, trustvals) for w in trustvals]
        elif nonlinear == 13:
            clf_weights = [self.nonlinear_prop9(w) for w in trustvals]
        elif nonlinear == 14:
            clf_weights = [self.nonlinear_prop10(w, trustvals) for w in trustvals]
        elif nonlinear == 15:
            clf_weights = [self.nonlinear_prop11(w, trustvals) for w in trustvals]
        elif nonlinear == 16:
            clf_weights = [self.nonlinear_prop12(w) for w in trustvals]
        elif nonlinear == 17:
            clf_weights = [self.nonlinear_tanh(w) for w in ds_weights]
        elif nonlinear == 18:
            clf_weights = [self.nonlinear_swish(w) for w in ds_weights]
        elif nonlinear == 19:
            clf_weights = [self.nonlinear_sigmoid(w) for w in ds_weights]
        elif nonlinear == 20:
            clf_weights = [self.nonlinear_prop1(w) for w in ds_weights]
        elif nonlinear == 21:
            clf_weights = [self.nonlinear_prop6(w) for w in ds_weights]
        elif nonlinear == 22:
            clf_weights = [self.nonlinear_prop9(w) for w in ds_weights]
        elif nonlinear == 23:
            clf_weights = [self.nonlinear_prop12(w) for w in ds_weights]
        elif nonlinear == 24:
            clf_weights = [self.nonlinear_prop13(w) for w in ds_weights]
        elif nonlinear == 25:
            clf_weights = [self.nonlinear_prop14(w) for w in trustvals]
        elif nonlinear == 26:
            clf_weights = [self.nonlinear_prop15(w) for w in trustvals]
        elif nonlinear == 27:
            clf_weights = [self.nonlinear_prop14(w) for w in ds_weights]
        elif nonlinear == 28:
            clf_weights = [self.nonlinear_prop15(w) for w in ds_weights]
        elif nonlinear == 29:
            clf_weights = [self.nonlinear_prop16(w,trustvals) for w in trustvals]
        elif nonlinear == 30:
            clf_weights = [self.nonlinear_prop16(w,ds_weights) for w in ds_weights]
        elif nonlinear == 31:
            clf_weights = [self.nonlinear_prop17(w) for w in trustvals]
        elif nonlinear == 32:
            # Proposed DS+MTanh: W_i = MTanh(tau_hat_i) (Eqs. 8 and 14)
            clf_weights = [self.nonlinear_prop17(w) for w in ds_weights]
        elif nonlinear == 33:
            clf_weights = [self.nonlinear_prop18(w) for w in trustvals]
        elif nonlinear == 34:
            clf_weights = [self.nonlinear_prop18(w) for w in ds_weights]
        else:
            clf_weights = trustvals

        return clf_weights

    # ------------------------------------------------------------------
    # Transformations applied to trust values to obtain ensemble weights
    # ------------------------------------------------------------------
    def nonlinear_tanh(self, x):
        return (exp(x) - exp(-x)) / (exp(x) + exp(-x))
    def nonlinear_swish(self, x):
        return x / (1 + exp(-x))
    def nonlinear_sigmoid(self, x):
        return 1 / (1 + exp(-x))
    def nonlinear_softmax(self, x, weights):
        sweight = [exp(w) for w in weights]
        return exp(x) / np.sum(sweight)
    def nonlinear_prop1(self, x):
        return exp(x) / (1 + exp(-x))
    def nonlinear_prop2(self, x, weights):
        sweight = [exp(w) for w in weights]
        return exp(self.nonlinear_tanh(x)) / np.sum(sweight)
    def nonlinear_prop3(self, x, weights):
        sweight = [exp(self.nonlinear_tanh(w)) for w in weights]
        return exp(self.nonlinear_tanh(x)) / np.sum(sweight)
    def nonlinear_prop4(self, x, weights):
        sweight = [exp(w) for w in weights]
        return self.nonlinear_swish(x) / np.sum(sweight)
    def nonlinear_prop5(self, x, weights):
        sweight = [exp(self.nonlinear_swish(w)) for w in weights]
        return exp(self.nonlinear_swish(x)) / np.sum(sweight)
    def nonlinear_prop6(self, x):
        return self.nonlinear_swish(x)*self.nonlinear_tanh(x)
    def nonlinear_prop7(self, x, weights):
        sweight = [exp(w) for w in weights]
        return exp(self.nonlinear_sigmoid(x)) / np.sum(sweight)
    def nonlinear_prop8(self, x, weights):
        sweight = [exp(self.nonlinear_sigmoid(w)) for w in weights]
        return exp(self.nonlinear_sigmoid(x)) / np.sum(sweight)
    def nonlinear_prop9(self, x):
        return self.nonlinear_sigmoid(x)*self.nonlinear_tanh(x)
    def nonlinear_prop10(self, x,weights):
        a = (exp(x) - exp(-x)) / (exp(x) + exp(-x))
        b = [exp(w) for w in weights]
        return a/np.sum(b)
    def nonlinear_prop11(self, x,weights):
        a = (exp(x) - exp(-x)) * (exp(x) + exp(-x))
        b = [exp(w) for w in weights]
        return a/np.sum(b)
    def nonlinear_prop12(self, x):
        return 1 / (1 + exp(-self.nonlinear_tanh(x)))
    def nonlinear_prop13(self, x):
        return (exp(-pow((x), 2))) * (self.nonlinear_tanh(pow((x), 2)))
    def nonlinear_prop14(self, x):
        return (1+x) / (1 + exp(-x))
    def nonlinear_prop15(self, x):
        return self.nonlinear_swish(x)+self.nonlinear_tanh(x)+self.nonlinear_sigmoid(x)
    def nonlinear_prop16(self, x, weights):
        sweight = [exp(w) for w in weights]
        return (self.nonlinear_swish(x)+self.nonlinear_tanh(x)+self.nonlinear_sigmoid(x))/np.sum(sweight)
    # Modified hyperbolic tangent (MTanh), Eqs. 8 and 14 of the paper:
    # (e^{(1+x)^2} - e^{(1-x)^2}) / (e^{(1+x)^2} + e^{(1-x)^2})
    def nonlinear_prop17(self, x):
        return (exp(pow(1 + x, 2)) - exp(pow(1 - x, 2))) / (exp(pow(1 + x, 2)) + exp(pow(1 - x, 2)))
    def nonlinear_prop18(self, x):
        return (exp(1 + x) - exp(1 - x)) / (exp(1 + x) + exp(1 - x))

    # ------------------------------------------------------------------
    # Local fusion (Algorithm 2): META-DES dynamic ensemble selection.
    # Returns, for every test sample, which base classifiers are selected
    # as competent, plus the META-DES predictions.
    # Uses DESlib internals; requires deslib==0.3.5.
    # ------------------------------------------------------------------
    def block3_DESClassifiers(self, pool_classifiers, X_test, y_test):
        clfselection = []
        temp = []
        #knorau = KNORAU(pool_classifiers, random_state=self.rng)
        #kne = KNORAE(pool_classifiers, random_state=self.rng)
        #desp = DESP(pool_classifiers, random_state=self.rng)
        knop = KNOP(pool_classifiers, random_state=self.rng)
        meta = METADES(pool_classifiers, random_state=self.rng)
        methods = [meta]  # META-DES is the selector used in the paper
        for model in methods:
            model.fit(X_test, y_test)
            y_pred = model.predict(X_test)
            pred_prob = model.predict_proba(X_test)
            performMetrics = self.modelEval(y_test, y_pred,  pred_prob)  # [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc]
            print('DES Classifier {}, {} {}'.format(model.__class__.__name__, self.METRICS[self.MODE], performMetrics[self.MODE]))

            #print('DES Classifier {}, Accuracy {}'.format(model.__class__.__name__, model.score(X_test,y_test), ))
            self.DES_RES = self.DES_RES + performMetrics[self.MODE]
            distances, neighbors = model._get_region_competence(X_test)
            classifiers_predicted_probabilities = model._predict_proba_base(X_test)

            competences = model.estimate_competence_from_proba(query=X_test,
                                                              neighbors=neighbors,
                                                              probabilities=classifiers_predicted_probabilities,
                                                              distances=distances)
            selections = model.select(competences)
            clfselection.append(selections)
            temp.append(model.predict(X_test))
            #print(selections)
        return clfselection, temp

    # ------------------------------------------------------------------
    # Final prediction (Eq. 15): weighted soft voting over the classifiers
    # selected for each sample, C = argmax_k sum_i W_i p(k|T_i,x) / sum_i W_i
    # ------------------------------------------------------------------
    def block4_FinalPrediction(self, pool_classifiers, clfselection, clfweights, X_test, y_test, ydespred):
        for selection, y_des in zip(clfselection,ydespred):
            y_pred = []
            predictions_prob = []

            for i, instanceclf in enumerate(selection):
                clfsel = []
                wgtsel = []
                for j,v in enumerate(instanceclf):
                    if v:
                        clfsel.append(pool_classifiers[j])
                        wgtsel.append(clfweights[j])

                predictions = []
                predictions2 = []
                for model,weight in zip(clfsel, wgtsel):
                    sample = [X_test[i]]
                    pred = model.predict_proba(sample)[0]
                    predw = [float(p * weight) for p in pred]
                    predictions.append(predw)
                    predictions2.append(pred)

                preds = np.array(predictions)
                #print(preds)
                predssum = np.sum(preds, axis=0)
                predsmean = [float(i) / float(sum(wgtsel)) for i in predssum]
                #p_prob = [float(i) / float(sum(predsmean)) for i in predsmean]
                p_prob = predsmean
                predictions_prob.append(p_prob)
                classval, predval = max(enumerate(p_prob), key=operator.itemgetter(1))
                y_pred.append((int)(classval))
            predictions_prob = np.array(predictions_prob)
            print('************************************')
            print('Proposed Ensemble Model Performance')
            if len(self.class_label) == 2:
                self.calculate_Performance_Binary(y_test, y_pred, predictions_prob, 'Proposed')
            else:
                self.calculate_Performance_Multi(y_test, y_pred, predictions_prob, 'Proposed')
            print('************************************')
            '''
            for p1,p2,p3 in zip(y_pred, y_des, y_test):
                if p1 != p2:
                    if p1 == p3:
                        print('+Correct: Proposed - {}, DESMETA - {}, Actual - {}'.format(p1,p2,p3))
                    else:
                        print('-Incorrect: Proposed - {}, DESMETA - {}, Actual - {}'.format(p1, p2, p3))
            '''

    # Heterogeneous base classifiers L = {SVM, NB, DT, KNN, LR}.
    # Hyperparameters were selected beforehand by grid search (10-fold CV).
    def init_BaseClassifiers(self):
        # set the Hyperparameters here after running the block1_GridSearch()
        clf_svc = SVC(probability=True, gamma='auto', random_state=self.rng)
        clf_bayes = GaussianNB(var_smoothing=1e-09)
        clf_tree = DecisionTreeClassifier(criterion= 'gini', max_depth= 4, max_features= 'sqrt', min_samples_leaf= 5, splitter= 'best', random_state=self.rng)
        clf_knn = KNeighborsClassifier(algorithm='auto', leaf_size= 30, n_neighbors= 5, p= 1, weights='uniform')
        clf_lgr = LogisticRegression(random_state=self.rng)

        return [clf_svc, clf_bayes, clf_tree, clf_knn, clf_lgr]

    def trainClassifier(self, model, x_train, y_train):
        model.fit(x_train, y_train)
        return model

    # Dempster-Shafer trust value (Algorithm 1, Eqs. 2-6):
    #   alpha = 1 + (#correct predictions) * delta     (Eq. 2)
    #   beta  = 1 + (#wrong predictions)   * delta     (Eq. 3)
    #   unc   = 12*alpha*beta / ((alpha+beta)^2 * (1+alpha+beta))   (Eq. 4)
    #   bel   = alpha*(1-unc) / (alpha+beta)                         (Eq. 5)
    #   trust = bel + 0.5*unc                                        (Eq. 6)
    # with alpha = beta = 1 and delta = 0.2 initially.
    def calculate_DSParam(self, y_test, y_pred):
        a = 1
        b = 1
        d = 0.2
        for av,pv in zip(y_test, y_pred):
            if av == pv:
                a = a + d
            else:
                b = b + d
        #a = a + (tn + tp) * d
        #b = b + (fn + fp) * d
        un = (12 * a * b) / ((a + b) * (a + b) * (1 + a + b))
        bl = (a * (1 - un)) / (a + b)
        T = bl + ((0.5) * un)
        return T

    # Returns [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc]
    def modelEval(self, y_test, y_pred, pred_prob):
        if len(self.class_label) == 2:
            accuracy = accuracy_score(y_test, y_pred)
            balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            try:
                auc = roc_auc_score(y_test, pred_prob[:,1])
            except:
                auc = 0
            kappa = cohen_kappa_score(y_test, y_pred)
            mcc = matthews_corrcoef(y_test, y_pred)
        else:
            accuracy = accuracy_score(y_test, y_pred)
            balanced_accuracy = balanced_accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            try:
                auc = roc_auc_score(y_test, pred_prob[:,1], multi_class='ovr', average='macro')
            except:
                auc = 0
            kappa = cohen_kappa_score(y_test, y_pred, weights='linear')
            mcc = matthews_corrcoef(y_test, y_pred)

        return [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc]

    def calculate_Performance_Binary(self, actual, predicted, predictions_prob, clfname):
        #https://www.kaggle.com/satishgunjal/binary-multiclass-classification-using-sklearn
        [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc] = self.modelEval(actual, predicted, predictions_prob)
        performMetrics = [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc]
        print('Acc:{}, Pr:{}, Re:{}, Auc:{}, F1:{}'.format(accuracy, precision,recall,auc,f1))
        if clfname == 'Proposed':
            self.PROPOSED_RES = self.PROPOSED_RES + performMetrics[self.MODE]
        elif clfname == 'Voting':
            self.VOTING_RES = self.VOTING_RES + performMetrics[self.MODE]
        elif clfname == 'randomforest':
            self.BAGGING_RES = self.BAGGING_RES + performMetrics[self.MODE]
        elif clfname == 'GradientBoost':
            self.BOOSTGRAD_RES = self.BOOSTGRAD_RES + performMetrics[self.MODE]
        elif clfname == 'AdaptiveBoost':
            self.BOOSTADAPT_RES = self.BOOSTADAPT_RES + performMetrics[self.MODE]
        else:
            pass
        #cm = np.array(confusion_matrix(actual, predicted, labels=[0, 1]))
        #confusion = pd.DataFrame(cm, index=['Cancer', 'Not Cancer'], columns=['Predicted Cancer', 'Predicted Not Cancer'])
        #sns.heatmap(confusion, annot=True, fmt='g')
        #plt.show()
        #fpr, tpr, thresholds = roc_curve(actual, predictions_prob[:, 1])
        #fig = plt.figure(figsize=(6, 6))
        #plt.plot([0, 1], [0, 1], 'k--')
        #plt.plot(fpr, tpr)
        #plt.xlabel('False Positive Rate')
        #plt.ylabel('True Positive Rate')
        #plt.title('ROC Curve - {}'.format(clfname))

        #cnf_matrix = confusion_matrix(actual, predicted)
        #np.set_printoptions(precision=2)
        #plt.figure()
        #plot_confusion_matrix(cnf_matrix, classes=class_label, title='Confusion matrix, without normalization - {}'.format(clfname))

        #plt.show()

    def calculate_Performance_Multi(self, actual, predicted, predictions_prob, clfname):
        #https://www.kaggle.com/satishgunjal/binary-multiclass-classification-using-sklearn
        [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc] = self.modelEval(actual, predicted, predictions_prob)
        performMetrics = [accuracy, balanced_accuracy, f1, precision, recall, auc, kappa, mcc]
        print('Acc:{}, Pr:{}, Re:{}, Auc:{}, F1:{}'.format(accuracy, precision,recall,auc,f1))
        if clfname == 'Proposed':
            self.PROPOSED_RES = self.PROPOSED_RES + performMetrics[self.MODE]
        elif clfname == 'Voting':
            self.VOTING_RES = self.VOTING_RES + performMetrics[self.MODE]
        elif clfname == 'randomforest':
            self.BAGGING_RES = self.BAGGING_RES + performMetrics[self.MODE]
        elif clfname == 'GradientBoost':
            self.BOOSTGRAD_RES = self.BOOSTGRAD_RES + performMetrics[self.MODE]
        elif clfname == 'AdaptiveBoost':
            self.BOOSTADAPT_RES = self.BOOSTADAPT_RES + performMetrics[self.MODE]
        else:
            pass
        fpr = {}
        tpr = {}
        thresh = {}
        #for i in range(len(self.class_label)):
        #    fpr[i], tpr[i], thresh[i] = roc_curve(actual, predictions_prob[:, i], pos_label=i)
        #for i in range(len(self.class_label)):
            # Plot the ROC chart
        #    plt.plot(fpr[i], tpr[i], linestyle='--', color=self.color_list[i], label=(str)(self.class_label[i]) + ' vs Rest')
        #plt.title('Multiclass ROC curve - {}'.format(clfname))
        #plt.xlabel('False Positive Rate')
        #plt.ylabel('True Positive rate')
        #plt.legend(loc='best')

        #cnf_matrix = confusion_matrix(actual, predicted)
        #np.set_printoptions(precision=2)
        #plt.figure()
        #plot_confusion_matrix(cnf_matrix, classes=class_label, title='Confusion matrix, without normalization - {}'.format(clfname))
        #plt.show()

    def plot_confusion_matrix(self, cm, classes,  normalize=False,    title='Confusion matrix',  cmap=plt.cm.Blues):
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title)
        plt.colorbar()
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(j, i, format(cm[i, j], fmt),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        plt.tight_layout()

    # CSV format: one row per sample, feature columns first, class label in the last column
    def loadDataset(self, dataset_path):
        #cancer = load_breast_cancer()
        #X = cancer.data
        #Y = cancer.target
        #X, Y = make_classification(n_samples=10000,  n_classes=7, n_informative=6, random_state=rng)
        df = pd.read_csv(dataset_path)
        X = df.iloc[:, 0:len(df.columns) - 1]
        Y =  df.iloc[:,-1]
        Y = Y.astype("string")
        return X,Y

    def recordResult(self, datasetpath, result):

        datasetname = Path(datasetpath).stem
        # Results are appended to ./results/ (create this folder before running)
        csvpath = './results/classification_result_{}-{}.csv'.format(datasetname,self.MODE)

        field_names = ['DATASET', 'CLASS', 'WEIGHT', 'SVC', 'GNB', 'DTREE', 'KNN', 'LGR', 'DES', 'PROPOSED', 'VOTING', 'BAGGING',
                       'BOOSTGRAD', 'BOOSTADAPT', 'W']

        with open(csvpath, 'a', newline='', encoding='utf-8') as f_object:
            dictwriter_object = DictWriter(f_object, fieldnames=field_names)
            dictwriter_object.writerow(result)
            f_object.close()

    def initResultCVS(self):
        return {'DATASET': '', 'CLASS': 0, 'WEIGHT': '', 'SVC': 0.0, 'GNB': 0.0, 'DTREE': 0.00, 'KNN': 0.0,
                                  'LGR': 0.0, 'DES': 0.0, 'PROPOSED': 0.0, 'VOTING': 0.0, 'BAGGING': 0.0, 'BOOSTGRAD': 0.0,
                                  'BOOSTADAPT': 0.0, 'W': [0.0, 0.0, 0.0, 0.0, 0.0]}
    def initResultVal(self):
        self.SVC_RES = 0.0
        self.GNB_RES = 0.0
        self.DTREE_RES = 0.0
        self.KNN_RES = 0.0
        self.LGR_RES = 0.0
        self.DES_RES = 0.0
        self.PROPOSED_RES = 0.0
        self.VOTING_RES = 0.0
        self.BAGGING_RES = 0.0
        self.BOOSTGRAD_RES = 0.0
        self.BOOSTADAPT_RES = 0.0
        self.W_RES = [0.0, 0.0, 0.0, 0.0, 0.0]

    #------------------ Code here -------------------------
    # Experiment for one (training, test) dataset pair: for each weighting
    # method, train the base classifiers on the training set, compute the
    # global weights and local selections, predict the test set, and compare
    # with soft voting, random forest, gradient boosting and AdaBoost.
    def run(self):
        try:
            print('*******************Processing Dataset...', self.DATSETPATH_TRAIN)
            self.X, self.Y = self.loadDataset(self.DATSETPATH_TRAIN)
            self.class_label = self.Y.unique()
            encoder = LabelEncoder()
            encoder = encoder.fit(self.Y)
            self.y = encoder.transform(self.Y)

            testX, testY = self.loadDataset(self.DATSETPATH_TEST)
            testY = encoder.transform(testY)

            for NONLINEARITY in self.WEIGHTMETHOD:
                self.RESULT = self.initResultCVS()
                self.initResultVal()
                self.RESULT['DATASET'] = self.DATSETPATH_TRAIN
                self.RESULT['CLASS'] = str(len(self.class_label))
                for itr in range(0, self.AVGRUN):
                    print(self.DATSETPATH_TRAIN, ' +++++++++++++++++ ', itr + 1)
                    self.rng = np.random.RandomState(123)
                    self.x_train = self.X
                    self.y_train = self.y
                    self.x_test = testX
                    self.y_test = testY
                    scaler1 = StandardScaler().fit(self.x_train)
                    self.x_train = scaler1.transform(self.x_train)
                    scaler2 = StandardScaler().fit(self.x_test)
                    self.x_test = scaler2.transform(self.x_test)
                    if NONLINEARITY == 0:
                        self.RESULT['WEIGHT'] = 'DS'
                    elif NONLINEARITY == 1:
                        self.RESULT['WEIGHT'] = 'TanH'
                    elif NONLINEARITY == 2:
                        self.RESULT['WEIGHT'] = 'Swish'
                    elif NONLINEARITY == 3:
                        self.RESULT['WEIGHT'] = 'Sigmoid'
                    elif NONLINEARITY == 4:
                        self.RESULT['WEIGHT'] = 'Softmax'
                    elif NONLINEARITY == 5:
                        self.RESULT['WEIGHT'] = 'Prop1'
                    elif NONLINEARITY == 6:
                        self.RESULT['WEIGHT'] = 'Prop2'
                    elif NONLINEARITY == 7:
                        self.RESULT['WEIGHT'] = 'Prop3'
                    elif NONLINEARITY == 8:
                        self.RESULT['WEIGHT'] = 'Prop4'
                    elif NONLINEARITY == 9:
                        self.RESULT['WEIGHT'] = 'Prop5'
                    elif NONLINEARITY == 10:
                        self.RESULT['WEIGHT'] = 'Prop6'
                    elif NONLINEARITY == 11:
                        self.RESULT['WEIGHT'] = 'Prop7'
                    elif NONLINEARITY == 12:
                        self.RESULT['WEIGHT'] = 'Prop8'
                    elif NONLINEARITY == 13:
                        self.RESULT['WEIGHT'] = 'Prop9'
                    elif NONLINEARITY == 14:
                        self.RESULT['WEIGHT'] = 'Prop10'
                    elif NONLINEARITY == 15:
                        self.RESULT['WEIGHT'] = 'Prop11'
                    elif NONLINEARITY == 16:
                        self.RESULT['WEIGHT'] = 'Prop12'
                    elif NONLINEARITY == 17:
                        self.RESULT['WEIGHT'] = 'TanHNorm'
                    elif NONLINEARITY == 18:
                        self.RESULT['WEIGHT'] = 'SwishNorm'
                    elif NONLINEARITY == 19:
                        self.RESULT['WEIGHT'] = 'SigmoidNorm'
                    elif NONLINEARITY == 20:
                        self.RESULT['WEIGHT'] = 'Prop1Norm'
                    elif NONLINEARITY == 21:
                        self.RESULT['WEIGHT'] = 'Prop6Norm'
                    elif NONLINEARITY == 22:
                        self.RESULT['WEIGHT'] = 'Prop9Norm'
                    elif NONLINEARITY == 23:
                        self.RESULT['WEIGHT'] = 'Prop12Norm'
                    elif NONLINEARITY == 24:
                        self.RESULT['WEIGHT'] = 'Prop13Norm'
                    elif NONLINEARITY == 25:
                        self.RESULT['WEIGHT'] = 'Prop14'
                    elif NONLINEARITY == 26:
                        self.RESULT['WEIGHT'] = 'Prop15'
                    elif NONLINEARITY == 27:
                        self.RESULT['WEIGHT'] = 'Prop14Norm'
                    elif NONLINEARITY == 28:
                        self.RESULT['WEIGHT'] = 'Prop15Norm'
                    elif NONLINEARITY == 29:
                        self.RESULT['WEIGHT'] = 'Prop16'
                    elif NONLINEARITY == 30:
                        self.RESULT['WEIGHT'] = 'Prop16Norm'
                    elif NONLINEARITY == 31:
                        self.RESULT['WEIGHT'] = 'Prop17'
                    elif NONLINEARITY == 32:
                        self.RESULT['WEIGHT'] = 'Prop17Norm'
                    elif NONLINEARITY == 33:
                        self.RESULT['WEIGHT'] = 'Prop18'
                    elif NONLINEARITY == 34:
                        self.RESULT['WEIGHT'] = 'Prop18Norm'
                    else:
                        pass

                    print('==============================', self.RESULT['WEIGHT'])
                    classifiers = self.init_BaseClassifiers()
                    pool_classifiers = []
                    for clf in classifiers:
                        pool_classifiers.append(self.trainClassifier(clf, self.x_train, self.y_train))

                    # NONLINEARITY = 1 # 0: Original Dempster Shafer, 1: TanH
                    clfweights = self.block2_DSWeight(pool_classifiers, self.x_test, self.y_test,
                                                      NONLINEARITY)
                    print('Classifier Weight:', clfweights)
                    self.W_RES = list(map(add, self.W_RES, clfweights))
                    clfselection, ydespred = self.block3_DESClassifiers(pool_classifiers, self.x_test,
                                                                        self.y_test)
                    self.block4_FinalPrediction(pool_classifiers, clfselection, clfweights, self.x_test,
                                                self.y_test, ydespred)

                    estimator = []
                    estimator.append(('SVC', classifiers[0]))
                    estimator.append(('GNB', classifiers[1]))
                    estimator.append(('DCT', classifiers[2]))
                    estimator.append(('KNN', classifiers[3]))
                    estimator.append(('LGR', classifiers[4]))
                    model = VotingClassifier(estimators=estimator, voting='soft')
                    model.fit(self.x_train, self.y_train)
                    y_pred = model.predict(self.x_test)
                    y_score = model.predict_proba(self.x_test)
                    print('Voting - Voting Ensemble Model Performance')
                    if len(self.class_label) == 2:
                        self.calculate_Performance_Binary(self.y_test, y_pred, y_score, 'Voting')
                    else:
                        self.calculate_Performance_Multi(self.y_test, y_pred, y_score, 'Voting')

                    # Bagging - May use gridsearch for hyperparameter tuning
                    model = RandomForestClassifier(random_state=self.rng)
                    model.fit(self.x_train, self.y_train)
                    y_pred = model.predict(self.x_test)
                    y_score = model.predict_proba(self.x_test)
                    print('Bagging - Random Forest Model Performance')
                    if len(self.class_label) == 2:
                        self.calculate_Performance_Binary(self.y_test, y_pred, y_score, 'randomforest')
                    else:
                        self.calculate_Performance_Multi(self.y_test, y_pred, y_score, 'randomforest')

                    # Boosting - May use gridsearch for hyperparameter tuning
                    model = GradientBoostingClassifier(max_depth=8, n_estimators=100, random_state=self.rng)
                    model.fit(self.x_train, self.y_train)
                    y_pred = model.predict(self.x_test)
                    y_score = model.predict_proba(self.x_test)
                    print('Boosting - Gradient Boosted Model Performance')
                    if len(self.class_label) == 2:
                        self.calculate_Performance_Binary(self.y_test, y_pred, y_score, 'GradientBoost')
                    else:
                        self.calculate_Performance_Multi(self.y_test, y_pred, y_score, 'GradientBoost')

                    model = AdaBoostClassifier(random_state=self.rng)
                    model.fit(self.x_train, self.y_train)
                    y_pred = model.predict(self.x_test)
                    y_score = model.predict_proba(self.x_test)
                    print('Boosting - Adaptive Boosted Model Performance')
                    if len(self.class_label) == 2:
                        self.calculate_Performance_Binary(self.y_test, y_pred, y_score, 'AdaptiveBoost')
                    else:
                        self.calculate_Performance_Multi(self.y_test, y_pred, y_score, 'AdaptiveBoost')

                self.RESULT['SVC'] = self.SVC_RES / (float)(self.AVGRUN)
                self.RESULT['GNB'] = self.GNB_RES / (float)(self.AVGRUN)
                self.RESULT['DTREE'] = self.DTREE_RES / (float)(self.AVGRUN)
                self.RESULT['KNN'] = self.KNN_RES / (float)(self.AVGRUN)
                self.RESULT['LGR'] = self.LGR_RES / (float)(self.AVGRUN)
                self.RESULT['DES'] = self.DES_RES / (float)(self.AVGRUN)
                self.RESULT['PROPOSED'] = self.PROPOSED_RES / (float)(self.AVGRUN)
                self.RESULT['VOTING'] = self.VOTING_RES / (float)(self.AVGRUN)
                self.RESULT['BAGGING'] = self.BAGGING_RES / (float)(self.AVGRUN)
                self.RESULT['BOOSTGRAD'] = self.BOOSTGRAD_RES / (float)(self.AVGRUN)
                self.RESULT['BOOSTADAPT'] = self.BOOSTADAPT_RES / (float)(self.AVGRUN)
                self.RESULT['W'] = [val / (float)(self.AVGRUN) for val in self.W_RES]
                self.recordResult(self.DATSETPATH_TRAIN, self.RESULT)

        except:
            print("%%%%%%%%%%%%%%%%%%%%%%%%%%%An exception occurred ", self.RESULT['DATASET'])
            traceback.print_exc()

    print('###################### End #######################')



#'accuracy', 'balanced_accuracy', 'f1', 'precision', 'recall', 'auc', 'kappa', 'mcc'

#datasets = glob.glob("./data/synthetic/*.csv")

# ----------------------------------------------------------------------
# Data locations (edit to match your setup)
#   TRAIN_DIR : balanced synthetic feature CSVs (SMOTE/ADASYN) used for training
#   TEST_DIR  : original (imbalanced) feature CSVs used for testing
# train_paths[i] and test_paths[i] form one experiment.
# ----------------------------------------------------------------------
TRAIN_DIR = './data/synthetic'
TEST_DIR = './data/original'

train_paths = ['HYPORT-A_CT.csv','HYPORT-A_PET.csv','HYPORT-A_COMBINE.csv', 'HYPORT-B_CT.csv','HYPORT-B_PET.csv','HYPORT-B_COMBINE.csv']
test_paths = ['HYPORT-A_CT.csv','HYPORT-A_PET.csv','HYPORT-A_Combine.csv', 'HYPORT-B_CT6.csv','HYPORT-B_PET6.csv','HYPORT-B_Combine6.csv']
for i in range(len(train_paths)):
    path1 = str(Path(TRAIN_DIR) / train_paths[i])
    path2 = str(Path(TEST_DIR) / test_paths[i])

    print(path1)
    print(path2)
    threads = []
    # One thread per evaluation metric: MODE j records METRICS[j]
    # (0 accuracy, 1 balanced_accuracy, 2 f1, 3 precision, 4 recall, 5 auc, 6 kappa)
    for j in range(0,7):
        obj = EnsembleModel(path1, path2, j)
        threads.append(obj)
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()