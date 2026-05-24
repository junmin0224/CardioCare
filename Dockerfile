# 1. 가벼운 파이썬 3.10 이미지 사용
FROM python:3.10-slim

# 2. 작업 디렉토리 설정
WORKDIR /app

# 3. 요구사항 파일 복사 및 설치
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. 소스 코드 복사
COPY src/ /app/src/

# 5. 컨테이너 실행 시 기본 명령(Entrypoint) 설정
CMD ["python", "src/inference.py"]