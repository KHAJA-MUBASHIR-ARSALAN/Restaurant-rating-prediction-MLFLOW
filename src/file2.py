import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

import dagshub
dagshub.init(repo_owner='KHAJA-MUBASHIR-ARSALAN', repo_name='Restaurant-rating-prediction-MLFLOW', mlflow=True)

# Load Wine dataset
wine = load_wine()
X = wine.data
y = wine.target
# Train test split
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)
# Define the params for RF model
max_depth=6
n_estimators = 6

mlflow.set_tracking_uri("https://dagshub.com/KHAJA-MUBASHIR-ARSALAN/Restaurant-rating-prediction-MLFLOW.mlflow")

mlflow.set_experiment('restaurant-rating')

with mlflow.start_run():
    rf = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,random_state=42)
    rf.fit(x_train,y_train)
    
    y_pred = rf.predict(x_test)

    accuracy = accuracy_score(y_test,y_pred)

    mlflow.log_metric('accuracy', accuracy)
    mlflow.log_param('max_depth',max_depth)
    mlflow.log_param('n_estimators',n_estimators)

    mlflow.log_params({
        'max_depth' : max_depth,
        'n_estimators' : n_estimators
    })

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True,fmt='d',cmap='Blues', xticklabels=wine.target_names, yticklabels= wine.target_names)
    plt.xlabel('predicted')
    plt.ylabel('actual')
    plt.title('confusion metrics')

    plt.savefig('confusion-metrics.png')

    # logging artifacts using mlfow


    mlflow.log_artifact('confusion-metrics.png')

    # saving this .py file as an artifact 

    mlflow.log_artifact(__file__)

    # log tags

    mlflow.set_tags({
        "Author": "khaja mubashir arsalan",
        "Project": "wine classification"
    })

    # log model

    mlflow.sklearn.log_model(rf, "Random forest model")

    print(accuracy)
