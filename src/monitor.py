import pandas as pd
import numpy as np
import logging
import json
from datetime import datetime
from scipy.stats import ks_2samp
from sklearn.metrics import balanced_accuracy_score
import joblib

# 1. 로깅(Logging) 설정: 화면 출력과 파일 저장을 동시에 수행
logger = logging.getLogger("CardioCare_Monitor")
logger.setLevel(logging.INFO)

# 파일 핸들러 (logs/inference.log에 저장)
import os
os.makedirs("logs", exist_ok=True)
file_handler = logging.FileHandler("logs/inference.log", encoding='utf-8')
file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)
logger.addHandler(file_handler)

# 콘솔 핸들러 (화면 출력)
console_handler = logging.StreamHandler()
console_formatter = logging.Formatter('%(levelname)s: %(message)s')
console_handler.setFormatter(console_formatter)
logger.addHandler(console_handler)

def load_data():
    """테스트용 데이터를 다시 불러옵니다."""
    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
    df = pd.read_csv(url, names=columns, na_values="?")
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    df = df.dropna() # 모니터링 테스트를 위해 결측치 단순 제거
    return df.drop('target', axis=1), df['target']

def simulate_data_drift(X, feature_name="chol", shift_amount=30, scale_factor=1.5):
    """특정 특성에 인위적으로 드리프트(분포 변화)를 발생시킵니다."""
    X_drifted = X.copy()
    X_drifted[feature_name] = (X_drifted[feature_name] + shift_amount) * scale_factor
    return X_drifted

def detect_drift_ks(X_ref, X_curr, continuous_features):
    """KS 검정을 사용하여 각 연속형 특성의 드리프트 여부를 판별합니다."""
    drift_flags = {}
    for feature in continuous_features:
        # 두 샘플의 분포를 비교하는 KS 검정 수행
        statistic, p_value = ks_2samp(X_ref[feature], X_curr[feature])
        
        # p-value가 0.05 미만이면 "분포가 유의미하게 달라졌다(드리프트 발생)"고 판단
        is_drifted = p_value < 0.05
        drift_flags[feature] = {"p_value": p_value, "drift_detected": is_drifted}
        
        if is_drifted:
            logger.warning(f"🚨 드리프트 탐지됨! 특성: {feature} (p-value: {p_value:.4f})")
    
    return drift_flags

def main():
    logger.info("=== CardioCare 모니터링 및 데이터 드리프트 시뮬레이션 시작 ===")
    
    # 데이터 로드
    X, y = load_data()
    continuous_cols = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    
    # ---------------------------------------------------------
    # [시뮬레이션을 위한 가상의 모델과 전처리 로드 대용]
    # 실제로는 MLflow에서 로드해야 하지만, 독립적인 실행을 위해 간단한 파이프라인을 재구성합니다.
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import RobustScaler
    from sklearn.linear_model import LogisticRegression
    
    cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', RobustScaler())]), continuous_cols),
        ('cat', SimpleImputer(strategy='most_frequent'), cat_cols)
    ])
    
    model = Pipeline([('preprocessor', preprocessor), ('classifier', LogisticRegression(random_state=42, C=0.01, solver='liblinear'))])
    
    # 전체 데이터로 학습 (시뮬레이션 베이스라인 구축)
    model.fit(X, y)
    baseline_pred = model.predict(X)
    baseline_acc = balanced_accuracy_score(y, baseline_pred)
    # ---------------------------------------------------------

    # 1. 원본 데이터로 추론 및 로깅 테스트
    logger.info("--- [정상 데이터 추론 로깅] ---")
    sample_input = X.iloc[[0]]
    prediction = model.predict(sample_input)[0]
    
    # 과제 요구사항: 타임스탬프, 모델 버전, 입력 shape, 예측값 로깅
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "model_version": "v1.0-logreg-tuned",
        "input_shape": list(sample_input.shape),
        "prediction": int(prediction),
        "actual_target": int(y.iloc[0]) # (가능한 경우) 실제 정답
    }
    logger.info(f"추론 로그 기록: {json.dumps(log_data)}")

    # 2. 드리프트 시뮬레이션 (콜레스테롤 수치를 인위적으로 변경)
    logger.info("--- [데이터 드리프트 시뮬레이션] ---")
    X_drifted = simulate_data_drift(X, feature_name="chol", shift_amount=50, scale_factor=1.2)
    
    # 3. KS 검정으로 드리프트 탐지
    drift_results = detect_drift_ks(X, X_drifted, continuous_cols)
    
    # 4. 성능 저하 가시화 (원본 vs 드리프트)
    drifted_pred = model.predict(X_drifted)
    drifted_acc = balanced_accuracy_score(y, drifted_pred)
    
    logger.info("--- [성능 저하 분석 보고] ---")
    logger.info(f"원본 데이터 Balanced Accuracy: {baseline_acc:.4f}")
    logger.info(f"드리프트 데이터 Balanced Accuracy: {drifted_acc:.4f}")
    
    performance_drop = baseline_acc - drifted_acc
    if performance_drop > 0:
        logger.error(f"⚠️ 경고: 드리프트로 인해 정확도가 {performance_drop:.4f} 만큼 하락했습니다!")
        logger.error("=> 재학습(Retraining) 파이프라인 트리거 권장.")
    
    logger.info("모니터링 시뮬레이션 완료. 결과는 logs/inference.log에 저장되었습니다.")

if __name__ == "__main__":
    main()