# CardioCare 

본 저장소는 임상 데이터를 활용하여 심장병 발병 가능성을 예측하는 'CardioCare' 시스템의 종단간(End-to-End) ML 파이프라인입니다.

## 재현 가이드 (Reproducibility)
아래 명령어를 순서대로 실행하시면 전체 파이프라인을 재현할 수 있습니다.

### 1. 환경 설정 및 데이터 준비
```bash
# 의존성 설치
pip install -r requirements.txt

# 전처리, 모델 3종 학습, 하이퍼파라미터 튜닝 실행
python src/train.py

# 4개의 필수 테스트 검증 (데이터 형태, 확률, 입력 범위, 결정론적 동작)
python -m unittest discover -s tests

# 컨테이너 빌드 및 실행
docker build -t cardiocare:1.0 .
docker run cardiocare:1.0

# 드리프트 시뮬레이션 및 KS 검정 결과 확인
python src/monitor.py
