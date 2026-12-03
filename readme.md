## 자전거 예측량 수요

1. 목 적
- 일자와 시간 입력 시 해당 시간에 대여되는 자전거 수요 예측

2. 필요 라이브러리
- requirements.txt를 참고한 뒤,
"pip install -U requirements.txt" 수행 시 자동으로 설치됩니다. 

3. 사용 방법
- `main.py`의 `PREPROCESSING_ENABLED` 값을 `True` 또는 `False`로 바꿔 전처리 적용 여부를 선택합니다.
- 값을 바꾼 뒤 `python main.py`를 실행해 모델을 다시 학습해야 합니다. `app.py`는 학습에 사용한 설정과 현재 설정이 다르면 예측을 중단합니다.
- `False`에서도 모델 입력에 필요한 날짜 숫자화, 범주형 인코딩, 결측치 처리는 유지됩니다.