import mlflow
import mlflow.sklearn

from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns
import dagshub
dagshub.init(repo_owner="r0shan-git", repo_name="Experiment-Tracking-using-MLFlow.mlflow", mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/r0shan-git/Experiment-Tracking-using-MLFlow.mlflow")



# load the wine dataset
wine=load_wine()
X=wine.data
y=wine.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.10,random_state=42)

# define the parameters for the RF model

max_depth=8
n_estimators=5

# Mention the experiment name

mlflow.set_experiment("MLOPS-Experiment model2")


with mlflow.start_run():
    rf=RandomForestClassifier(max_depth=max_depth,n_estimators=n_estimators,random_state=42)
    rf.fit(X_train,y_train)
    y_pred=rf.predict(X_test)

    acc=accuracy_score(y_test,y_pred)

    mlflow.log_metric("accuracy",acc)
    mlflow.log_param("max_depth",max_depth)
    mlflow.log_param("n_estimators",n_estimators)

    # creating confusion matrix plot
    cm=confusion_matrix(y_test,y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')

    # save the plot to a file  and  tracking api
    plt.savefig("confusion_matrix.png")

    # log artifact using mlflow
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact(__file__)

    # tags
    mlflow.set_tags({
    "Author": "Your Name",
    "project": "Wine Classification"
})
    # log the model
    mlflow.sklearn.log_model(rf,"Random-Forest-Model")

    print(f"Accuracy: {acc}")
