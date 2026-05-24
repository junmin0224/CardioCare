import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

# (가정) 실제 서비스(inference.py)에서 사용할 입력값 검증 함수
def validate_clinical_ranges(df):
    """임상적으로 유효한 범위인지 검증합니다."""
    if not df['chol'].between(0, 600).all():
        raise ValueError("콜레스테롤(chol) 수치가 임상적 유효 범위(0~600)를 벗어났습니다.")
    return True

class TestCardioCarePipeline(unittest.TestCase):
    
    def setUp(self):
        """테스트를 실행하기 전, 가상의 데이터와 모델을 준비합니다."""
        # 1. 가상의 환자 데이터 3명 생성
        self.X_dummy = pd.DataFrame({
            'age': [52, 45, 60],
            'chol': [250, 180, 290] # 정상 범위
        })
        self.y_dummy = np.array([1, 0, 1])
        
        # 2. 가상의 로지스틱 회귀 모델 학습 (동작 검증용)
        self.model = LogisticRegression(random_state=42)
        self.model.fit(self.X_dummy, self.y_dummy)

    def test_output_shape(self):
        """[요구사항 1] 예측 결과의 shape가 입력 shape와 일치하는지 검증"""
        predictions = self.model.predict(self.X_dummy)
        self.assertEqual(predictions.shape[0], self.X_dummy.shape[0], 
                         "입력된 환자 수와 예측 결과의 수가 다릅니다!")

    def test_probability_range(self):
        """[요구사항 2] 예측 확률이 [0, 1] 범위 내에 있고 행마다 합이 1인지 검증"""
        probas = self.model.predict_proba(self.X_dummy)
        
        # 확률이 0과 1 사이인지
        self.assertTrue((probas >= 0.0).all() and (probas <= 1.0).all(), 
                        "확률값이 0과 1 사이를 벗어났습니다!")
        
        # 각 행의 확률 합이 약 1.0인지 (소수점 오차 허용)
        sums = np.sum(probas, axis=1)
        np.testing.assert_allclose(sums, 1.0, err_msg="클래스 확률의 합이 1이 되지 않습니다!")

    def test_input_value_range(self):
        """[요구사항 3] 임상적으로 범위가 정해진 특성(chol) 범위 검증"""
        # 정상 데이터는 통과해야 함
        self.assertTrue(validate_clinical_ranges(self.X_dummy))
        
        # 비정상 데이터(콜레스테롤 800)는 에러(ValueError)를 발생시켜야 함
        bad_data = pd.DataFrame({'age': [50], 'chol': [800]})
        with self.assertRaises(ValueError):
            validate_clinical_ranges(bad_data)

    def test_determinism(self):
        """[요구사항 4] 고정 시드에서 파이프라인이 결정론적인지 (동일 입력 -> 동일 출력) 검증"""
        # 첫 번째 예측
        pred_1 = self.model.predict(self.X_dummy)
        probas_1 = self.model.predict_proba(self.X_dummy)
        
        # 두 번째 예측 (완전히 똑같은 입력)
        pred_2 = self.model.predict(self.X_dummy)
        probas_2 = self.model.predict_proba(self.X_dummy)
        
        # 결과가 100% 일치해야 함
        np.testing.assert_array_equal(pred_1, pred_2, err_msg="동일 입력에 대한 예측 결과가 다릅니다!")
        np.testing.assert_array_equal(probas_1, probas_2, err_msg="동일 입력에 대한 예측 확률이 다릅니다!")

if __name__ == "__main__":
    unittest.main()