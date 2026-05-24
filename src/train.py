import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import ssl                                                                
ssl._create_default_https_context = ssl._create_unverified_context        
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def main():
    # 1. 데이터 불러오기 및 타깃 이진화
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
               "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    df = pd.read_csv(url, names=columns, na_values="?")
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    df = df.drop_duplicates()

    # 2. 누수 방지를 위한 데이터 분할
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 3. 전처리 파이프라인
    numeric_features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    categorical_features = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 4. 특성 선택
    selector = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42))
    selector.fit(X_train_processed, y_train)
    selected_mask = selector.get_support()
    
    X_train_selected = X_train_processed[:, selected_mask]
    X_test_selected = X_test_processed[:, selected_mask]

    # 5. MLflow 실험 세팅
    mlflow.set_experiment("CardioCare_Model_Comparison")
    print("=== 🚀 모델 학습 및 평가 시작 ===")

    # 6. 기본 모델 비교
    models = {
        "Logistic_Regression": LogisticRegression(random_state=42, max_iter=1000),
        "SVC": SVC(probability=True, random_state=42),
        "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    for model_name, model in models.items():
        with mlflow.start_run(run_name=model_name):
            model.fit(X_train_selected, y_train)
            y_pred = model.predict(X_test_selected)
            
            b_acc = balanced_accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred)
            rec = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            mlflow.log_param("model_type", model_name)
            mlflow.set_tag("model_family", model_name)
            mlflow.log_metrics({"balanced_accuracy": b_acc, "precision": prec, "recall": rec, "f1_score": f1})
            mlflow.sklearn.log_model(model, "model")
            
            print(f"[{model_name}] Recall: {rec:.4f} / Balanced Acc: {b_acc:.4f}")

    # 7. 최적 모델 하이퍼파라미터 튜닝 (Logistic Regression)
    print("\n=== 🔍 최적 모델(Logistic Regression) 하이퍼파라미터 튜닝 ===")
    param_grid = {'C': [0.01, 0.1, 1, 10, 100], 'penalty': ['l2'], 'solver': ['lbfgs', 'liblinear']}
    
    grid_search = GridSearchCV(
        estimator=LogisticRegression(random_state=42, max_iter=1000),
        param_grid=param_grid, cv=5, scoring='recall', n_jobs=-1
    )

    with mlflow.start_run(run_name="Logistic_Regression_Tuned"):
        grid_search.fit(X_train_selected, y_train)
        best_model = grid_search.best_estimator_
        y_pred_tuned = best_model.predict(X_test_selected)
        
        rec_tuned = recall_score(y_test, y_pred_tuned)
        
        mlflow.log_param("model_type", "Logistic_Regression_Tuned")
        mlflow.log_params(grid_search.best_params_)
        mlflow.log_metrics({"recall": rec_tuned, "best_cv_recall": grid_search.best_score_})
        mlflow.sklearn.log_model(best_model, "tuned_model")
        
        print(f"[최종 튜닝 완료] Test Recall: {rec_tuned:.4f} / Best Params: {grid_search.best_params_}")

if __name__ == "__main__":
    main()