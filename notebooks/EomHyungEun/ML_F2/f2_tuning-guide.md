# F2 Score 최적화를 위한 하이퍼파라미터 조정 가이드

## 📊 F2 Score란?

**F2 Score = (1 + β²) × (Precision × Recall) / (β² × Precision + Recall)**
- β = 2일 때, Recall에 **4배의 가중치** 부여
- F1 Score는 Precision과 Recall을 동등하게 보지만, F2는 **Recall 중심**
- **False Negative(놓친 양성) 최소화**가 목표

### 언제 F2 Score를 사용하나?
- 의료 진단 (암 검출, 질병 예측)
- 사기 탐지 (놓치면 큰 손실)
- 고객 이탈 예측 (Revenue=1을 놓치면 매출 손실)
- **비용 불균형**: FN의 비용 > FP의 비용

---

## 🎯 F2 Score 향상을 위한 파라미터 전략

### 1. **class_weight (가장 중요!)**

```python
# 우선순위 순서:
"rf__class_weight": [
    {0: 1, 1: 5},              # 1순위: 소수 클래스 5배 가중치
    {0: 1, 1: 10},             # 2순위: 더 극단적 가중치
    "balanced_subsample",      # 3순위: 동적 균형
    "balanced",                # 4순위: 정적 균형
]
```

**효과**: 
- 소수 클래스(Revenue=1)를 잘못 분류하는 데 큰 페널티
- Recall 급격히 향상 (Precision은 약간 희생)

**추천 값**:
- 불균형 비율이 1:10 → `{0: 1, 1: 5}`
- 불균형 비율이 1:50 → `{0: 1, 1: 10}` 또는 `{0: 1, 1: 20}`
- 불균형 비율이 1:100+ → `{0: 1, 1: 50}`

---

### 2. **max_depth (트리 깊이)**

```python
"rf__max_depth": [30, 40, 50, None]  # 깊게!
```

**효과**:
- 깊은 트리 → 소수 클래스의 복잡한 패턴 포착
- `None` (무제한) 사용 시 Recall 최대화
- 단, 과적합 위험 증가 → CV로 검증 필수

**추천 전략**:
- 초기 탐색: `[20, 30, 40, None]`
- F2 향상 우선: `[40, 50, 60, None]` (깊게)
- 과적합 방지: `[20, 25, 30]` (얕게)

---

### 3. **min_samples_leaf (리프 노드 최소 샘플)**

```python
"rf__min_samples_leaf": [1, 2]  # 작게!
```

**효과**:
- 1 또는 2 설정 시 → 소수 클래스 하나만 있어도 리프 노드 생성
- Recall 향상 (세밀한 분류)
- 과적합 위험 증가

**추천 값**:
- F2 최대화: `[1, 2]`
- 안정성 중시: `[3, 5, 10]`

---

### 4. **min_samples_split (분할 최소 샘플)**

```python
"rf__min_samples_split": [2, 5, 10]
```

**효과**:
- 작을수록 더 많은 분할 → Recall 향상
- 2가 최소값

**추천 전략**:
- F2 우선: `[2, 5]`
- 과적합 방지: `[10, 20]`

---

### 5. **n_estimators (트리 개수)**

```python
"rf__n_estimators": [500, 800, 1000, 1500]
```

**효과**:
- 많을수록 안정적 (앙상블 효과)
- 500개 이상 권장
- 계산 시간 증가

**추천 값**:
- 빠른 실험: `[300, 500]`
- 최종 모델: `[1000, 1500, 2000]`

---

### 6. **criterion (분할 기준)**

```python
"rf__criterion": ["gini", "entropy"]
```

**효과**:
- **entropy**: 정보 이득 기반, 불균형 데이터에 유리
- **gini**: 불순도 기반, 계산 빠름

**추천**:
- F2 우선: `"entropy"` 먼저 시도
- 균형: 둘 다 테스트

---

### 7. **max_features (피처 샘플링)**

```python
"rf__max_features": ["sqrt", "log2", 0.5, 0.7]
```

**효과**:
- 작을수록 트리 간 다양성 증가 → 앙상블 효과
- 너무 작으면 정보 부족

**추천**:
- 기본: `"sqrt"` (√n_features)
- 많은 피처: `"log2"` 또는 `0.5`
- 적은 피처: `0.7` 또는 `0.9`

---

### 8. **min_impurity_decrease (불순도 감소 최소)**

```python
"rf__min_impurity_decrease": [0.0, 0.001]
```

**효과**:
- 0.0 → 모든 분할 허용 (Recall↑)
- 크면 → 의미 있는 분할만 (과적합 방지)

**추천**:
- F2 최대화: `0.0`
- 과적합 방지: `0.001` ~ `0.01`

---

## 🔥 최적 조합 예시

### **극단적 Recall 우선 (F2 최대화)**
```python
{
    "rf__n_estimators": 1500,
    "rf__max_depth": None,
    "rf__class_weight": {0: 1, 1: 10},
    "rf__min_samples_split": 2,
    "rf__min_samples_leaf": 1,
    "rf__max_features": "sqrt",
    "rf__criterion": "entropy",
    "rf__min_impurity_decrease": 0.0,
}
```

### **균형 잡힌 접근 (과적합 방지)**
```python
{
    "rf__n_estimators": 1000,
    "rf__max_depth": 40,
    "rf__class_weight": {0: 1, 1: 5},
    "rf__min_samples_split": 5,
    "rf__min_samples_leaf": 2,
    "rf__max_features": "sqrt",
    "rf__criterion": "entropy",
    "rf__min_impurity_decrease": 0.001,
}
```

---

## 📈 튜닝 프로세스

### 1단계: 넓은 탐색
```python
"n_iter": 30,
"params": {
    "rf__class_weight": ["balanced", {0: 1, 1: 5}, {0: 1, 1: 10}],
    "rf__max_depth": [20, 30, None],
    "rf__n_estimators": [500, 1000],
}
```

### 2단계: 세밀한 조정
상위 3개 모델의 파라미터 주변 탐색:
```python
# 예: 최적 class_weight가 {0: 1, 1: 5}였다면
"rf__class_weight": [{0: 1, 1: 4}, {0: 1, 1: 5}, {0: 1, 1: 6}, {0: 1, 1: 7}],
```

### 3단계: 앙상블 (선택)
상위 5개 모델을 Voting/Stacking으로 결합

---

## ⚠️ 주의사항

### 1. **과적합 검증**
```python
# CV F2와 Test F2의 차이를 확인
if cv_f2 - test_f2 > 0.05:
    print("과적합 의심 → max_depth, min_samples_leaf 증가")
```

### 2. **클래스 비율 확인**
```python
print(y_train.value_counts(normalize=True))
# 예: 0: 0.85, 1: 0.15 → 1:6 불균형 → {0: 1, 1: 4~6} 적절
```

### 3. **Precision이 너무 낮으면**
```python
# Precision < 0.3 → 너무 많은 False Positive
# 해결: class_weight 가중치 감소 (10 → 5)
```

### 4. **계산 시간 관리**
```python
# n_estimators × max_depth 증가 시 시간 급증
# n_jobs=-1 활용, 배치 크기 조정
```

---

## 🚀 빠른 실행 가이드

### 1. 코드 실행
```bash
python f2_optimization.py
```

### 2. 결과 분석
- CV Leaderboard에서 **mean_test_f2** 상위 모델 확인
- Test Leaderboard에서 **test_f2**와 **test_rec** 확인
- CV-Test 차이가 작은 모델 선택 (일반화 성능)

### 3. 파라미터 해석
```
Top 1 Model:
  rf__class_weight: {0: 1, 1: 7}     ← 소수 클래스 7배 가중
  rf__max_depth: None                ← 무제한 깊이
  rf__min_samples_leaf: 1            ← 최소 규제
→ 해석: 극단적으로 Recall 우선 전략
```

---

## 📚 추가 최적화 기법

### 1. **Threshold 조정**
```python
# 기본 threshold=0.5 대신 최적값 찾기
from sklearn.metrics import precision_recall_curve

precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
f2_scores = (5 * precision * recall) / (4 * precision + recall)
best_threshold = thresholds[np.argmax(f2_scores)]

y_pred_optimized = (y_proba >= best_threshold).astype(int)
```

### 2. **SMOTE (오버샘플링)**
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

### 3. **다른 모델 시도**
- **XGBoost**: `scale_pos_weight` 파라미터
- **LightGBM**: `is_unbalance=True`
- **CatBoost**: `class_weights` 지원

---

## 🎓 핵심 요약

| 파라미터 | F2 향상 방향 | 리스크 |
|---------|------------|--------|
| `class_weight` | 소수 클래스 가중치 ↑ (5~10배) | Precision ↓ |
| `max_depth` | 깊게 (40~None) | 과적합 |
| `min_samples_leaf` | 작게 (1~2) | 과적합 |
| `min_samples_split` | 작게 (2~5) | 과적합 |
| `n_estimators` | 많게 (1000+) | 시간 증가 |
| `criterion` | entropy 우선 | - |

**핵심**: `class_weight` > `max_depth` > `min_samples_leaf` 순으로 영향력이 큼!
