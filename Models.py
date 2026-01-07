#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score

from sklearn.metrics import accuracy_score

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.neighbors import KNeighborsClassifier




# In[2]:


dataset= pd.read_csv("training.csv")
testset=pd.read_csv("test.csv")


# In[3]:


dataset.columns = dataset.columns.str.strip().str.replace('\t','',regex=False)
testset.columns = testset.columns.str.strip().str.replace('\t','',regex=False)


# In[4]:


categorical_cols = [
    'Marital status',
    'Application mode',
    'Course',
    'Daytime/evening attendance',
    'Previous qualification',         
    'Nationality',
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation"
]

binary_cols = [
    'Displaced',
    'Educational special needs',
    'Debtor',
    'Tuition fees up to date',
    'Gender',
    'Scholarship holder',
    'International'
]

numeric_cols = [
    'Application order',
    'Previous qualification (grade)',
    'Admission grade',
    'Age at enrollment',
    'Curricular units 1st sem (credited)',
    'Curricular units 1st sem (enrolled)',
    'Curricular units 1st sem (evaluations)',
    'Curricular units 1st sem (approved)',
    'Curricular units 1st sem (grade)',
    'Curricular units 1st sem (without evaluations)',
    'Curricular units 2nd sem (credited)',
    'Curricular units 2nd sem (enrolled)',
    'Curricular units 2nd sem (evaluations)',
    'Curricular units 2nd sem (approved)',
    'Curricular units 2nd sem (grade)',
    'Curricular units 2nd sem (without evaluations)',
    'Unemployment rate',
    'Inflation rate',
    'GDP'
]

target_col = 'Target'


# In[5]:


X=dataset.drop(columns=["Target"])
y=dataset["Target"]


# In[6]:


num_impute_machine= SimpleImputer(strategy='median')
scale_machine= StandardScaler()
category_impute_machine= SimpleImputer(strategy='most_frequent')
encode_machine= OneHotEncoder(handle_unknown='ignore', drop='if_binary',sparse_output=False)
select_k_best_machine= SelectKBest(score_func= f_classif)

num_pipe= Pipeline([('num impute', num_impute_machine ),('scaler', scale_machine)])
category_pipe= Pipeline([('category impute',category_impute_machine),('encoder',encode_machine)])
preprocessor_machine= ColumnTransformer([('num',num_pipe,numeric_cols),('category',category_pipe,categorical_cols + binary_cols)])


feature_select_machine= SelectKBest(score_func=f_classif)

k_fold_splitter = StratifiedKFold(n_splits=5,shuffle=True,random_state=10)




# In[ ]:





# In[7]:


pipe_knn = Pipeline([
    ('pre',preprocessor_machine),
    ('select',select_k_best_machine),
    ('knn', KNeighborsClassifier())
])

grid_knn={
    'select__k':[20,30,40,50,60,80],
    'knn__n_neighbors':[3,5,7,9,11,13,15],
    'knn__weights':['uniform', 'distance'],
    'knn__metric': ['manhattan','euclidean']
}
search_knn= GridSearchCV(
    pipe_knn,
    param_grid= grid_knn,
    cv=k_fold_splitter,
    scoring='accuracy',
    n_jobs=-1
    
)
search_knn.fit(X,y)


# In[8]:


print("Best accuracy: ", search_knn.best_score_)
print("Best parameters: ", search_knn.best_params_)


# In[9]:


from sklearn.tree import DecisionTreeClassifier
num_pipe_tree=Pipeline([('imputer', SimpleImputer(strategy='median'))])

processor_machine_tree= ColumnTransformer([
    ('num',num_pipe_tree,numeric_cols),
    ('cat', category_pipe,categorical_cols + binary_cols)
])
tree_machine= DecisionTreeClassifier(random_state=10)
pipe_tree= Pipeline([
    ('pre',processor_machine_tree),
    ('select', select_k_best_machine),
    ('tree', tree_machine )
    
])
grid_tree={
    'select__k': [20,30,40,50,60,80],
    'tree__max_depth':[4,5,10,15,20],
    'tree__criterion':['gini','entropy'],
    'tree__min_samples_split': [2,5,10]
}

search_tree= GridSearchCV(
    pipe_tree,
    grid_tree,
    cv=k_fold_splitter,
    scoring='accuracy',
    n_jobs=-1
)
search_tree.fit(X,y)


# In[10]:


print("Best accuracy: ", search_tree.best_score_)
print("Best parameters: ", search_tree.best_params_)


# In[11]:


from sklearn.naive_bayes import GaussianNB
import warnings
warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)


bayes_machine= GaussianNB()

pipe_bayes=Pipeline([
    ('pre',preprocessor_machine),
    ('select', select_k_best_machine),
    ('bayes', bayes_machine)
])

grid_bayes={
    'select__k':[20,30,40,50,60,80],
    'bayes__var_smoothing':[1e-9,1e-8,1e-7,1e-6]
}
search_bayes= GridSearchCV(
    pipe_bayes,
    grid_bayes,
    cv=k_fold_splitter,
    scoring='accuracy',
    n_jobs=1
    
)
search_bayes.fit(X,y)


# In[12]:


print("Best score: ", search_bayes.best_score_)
print("Best parameters: ", search_bayes.best_params_)


# In[13]:


from sklearn.neural_network import MLPClassifier

neural_machine= MLPClassifier(random_state=10)

pipe_neural=Pipeline([
    ('pre', preprocessor_machine),
    ('select',select_k_best_machine),
    ('neural', neural_machine)
])
grid_neural={
    'select__k':[20,30,40,50,60,80],
    'neural__hidden_layer_sizes':[(32,),(64,),(32,16)],
    'neural__alpha':[1e-4,1e-3,1e-2],
    'neural__learning_rate_init':[1e-3,5e-4],
    'neural__batch_size':[64,128],
    'neural__max_iter':[300],
    'neural__early_stopping': [True]
    
}
search_neural= GridSearchCV(
    pipe_neural,
    grid_neural,
    cv=k_fold_splitter,
    scoring='accuracy',
    n_jobs=-1
)
search_neural.fit(X,y)


# In[14]:


print("Best score: ", search_neural.best_score_)
print("Best parameter: ", search_neural.best_params_)


# In[15]:


print("KNN: ", search_knn.best_score_)
print("Decision Tree: ", search_tree.best_score_)
print("Naive Bayes: ", search_bayes.best_score_)
print("Neural Net: ", search_neural.best_score_)


# In[16]:


import matplotlib.pyplot as plt
acc_knn= search_knn.best_score_
acc_tree= search_tree.best_score_
acc_nb= search_bayes.best_score_
acc_nn= search_neural.best_score_

results={
    "KNN": acc_knn *100,
    "Decision Tree": acc_tree *100,
    "Naive Bayes": acc_nb*100,
    "Neural Network": acc_nn *100
}

plt.figure(figsize=(10,8))
plt.bar(results.keys(),results.values(),color=["pink","orange","green","blue"])
plt.ylabel("Accuracy (%)")
plt.title("Classifier Comparison on Cross Validation Accuracy")
for model, acc in results.items():
    plt.text(model, acc + 0.5, f"{acc:.2f}%", ha='center', fontsize=10)
plt.show()


# In[17]:


y_pred= search_neural.predict(testset)


# In[18]:


np.savetxt("my_prediction.txt", y_pred, fmt='%d')


# In[ ]:




