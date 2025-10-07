# -*- coding: utf-8 -*-
"""
2022-2024 최신 데이터로 재분석

목표:
1. 전처리된 2022-2024 데이터 로드
2. 기존 매출 데이터와 병합
3. 상관분석 재실행
4. 다중회귀분석 재실행
5. R² 개선 여부 확인
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Setup paths
BASE_DIR = Path(r"C:\Users\asus\DMU\BigData_Campus")
IDEAV2_DIR = BASE_DIR / "ideav2"
OUTPUT_DIR = IDEAV2_DIR / "results" / "external_factors"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("2022-2024 최신 데이터로 재분석")
print("=" * 80)
print()

# ===========================================================================
# 1. 데이터 로드
# ===========================================================================
print("[1] 데이터 로드...")
print("-" * 80)

# 1-1. 전처리된 2022-2024 데이터
new_data_file = OUTPUT_DIR / "preprocessed_2022_2024_data.csv"
df_new = pd.read_csv(new_data_file, encoding='utf-8-sig')
print(f"  2022-2024 데이터: {len(df_new)}개 시장, {len(df_new.columns)}개 컬럼")

# 1-2. 기존 매출 데이터 (Step3 결과)
old_result_file = OUTPUT_DIR / "step2_weather_vulnerability.csv"
df_old = pd.read_csv(old_result_file, encoding='utf-8-sig')
print(f"  기존 매출 데이터: {len(df_old)}개 시장, {len(df_old.columns)}개 컬럼")
print()

# ===========================================================================
# 2. 데이터 병합
# ===========================================================================
print("[2] 데이터 병합...")
print("-" * 80)

# 시장명으로 병합
df_merged = pd.merge(
    df_old[['시장명', 'MZ매출_증감률', '점포_증감률']],
    df_new,
    on='시장명',
    how='inner'
)
print(f"  병합 결과: {len(df_merged)}개 시장")
print()

# 컬럼명 확인
print("사용 가능한 외부 요인 컬럼:")
external_cols = [col for col in df_merged.columns if col not in ['시장명', 'MZ매출_증감률', '점포_증감률']]
for i, col in enumerate(external_cols, 1):
    print(f"  {i}. {col}")
print()

# ===========================================================================
# 3. 상관분석
# ===========================================================================
print("[3] 상관분석 (2022-2024 데이터)...")
print("-" * 80)

correlations = []
for col in external_cols:
    valid_data = df_merged[[col, 'MZ매출_증감률']].dropna()
    if len(valid_data) > 0 and valid_data[col].std() > 0:
        corr, pvalue = stats.pearsonr(valid_data[col], valid_data['MZ매출_증감률'])
        correlations.append({
            '변수': col,
            '상관계수': corr,
            'p-value': pvalue,
            '유의성': '***' if pvalue < 0.001 else '**' if pvalue < 0.01 else '*' if pvalue < 0.05 else ''
        })

corr_df = pd.DataFrame(correlations).sort_values('상관계수', ascending=False, key=abs)
print(corr_df.to_string(index=False))
print()

# 기존 분석과 비교
print("기존 분석 결과 (2016-2020 데이터):")
print("  버스접근성: -0.078")
print("  지하철접근성: -0.043")
print("  카페 수: -0.042")
print("  음식점 수: -0.044")
print()

# ===========================================================================
# 4. 다중회귀분석 준비
# ===========================================================================
print("[4] 다중회귀분석 데이터 준비...")
print("-" * 80)

# 독립변수 선택 (0이 아닌 것만)
feature_columns = []
for col in external_cols:
    if df_merged[col].sum() > 0:  # 0이 아닌 컬럼만
        feature_columns.append(col)

print(f"사용할 독립변수: {len(feature_columns)}개")
for i, col in enumerate(feature_columns, 1):
    print(f"  {i}. {col}")
print()

# 종속변수
target = 'MZ매출_증감률'

# 결측치 제거
analysis_df = df_merged[[target] + feature_columns].dropna()
print(f"분석 대상: {len(analysis_df)}개 시장")
print()

# ===========================================================================
# 5. 데이터 분할
# ===========================================================================
print("[5] 데이터 분할...")
print("-" * 80)

X = analysis_df[feature_columns]
y = analysis_df[target]

# Train/Test split (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"  훈련 데이터: {len(X_train)}개")
print(f"  테스트 데이터: {len(X_test)}개")
print()

# 정규화
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===========================================================================
# 6. 모델 1: 선형 회귀
# ===========================================================================
print("[6] 모델 1: 선형 회귀 (Linear Regression)...")
print("-" * 80)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)

# 예측
y_train_pred_lr = lr_model.predict(X_train_scaled)
y_test_pred_lr = lr_model.predict(X_test_scaled)

# 평가
r2_train_lr = r2_score(y_train, y_train_pred_lr)
r2_test_lr = r2_score(y_test, y_test_pred_lr)
mae_test_lr = mean_absolute_error(y_test, y_test_pred_lr)
rmse_test_lr = np.sqrt(mean_squared_error(y_test, y_test_pred_lr))

print(f"  R² (훈련): {r2_train_lr:.4f}")
print(f"  R² (테스트): {r2_test_lr:.4f}")
print(f"  MAE (테스트): {mae_test_lr:.2f}%")
print(f"  RMSE (테스트): {rmse_test_lr:.2f}%")
print()

# 회귀 계수
coefficients = pd.DataFrame({
    '변수': feature_columns,
    '계수': lr_model.coef_
}).sort_values('계수', ascending=False, key=abs)

print("회귀 계수 (절대값 순):")
print(coefficients.to_string(index=False))
print()

# ===========================================================================
# 7. 모델 2: Random Forest
# ===========================================================================
print("[7] 모델 2: Random Forest...")
print("-" * 80)

rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# 예측
y_train_pred_rf = rf_model.predict(X_train)
y_test_pred_rf = rf_model.predict(X_test)

# 평가
r2_train_rf = r2_score(y_train, y_train_pred_rf)
r2_test_rf = r2_score(y_test, y_test_pred_rf)
mae_test_rf = mean_absolute_error(y_test, y_test_pred_rf)
rmse_test_rf = np.sqrt(mean_squared_error(y_test, y_test_pred_rf))

print(f"  R² (훈련): {r2_train_rf:.4f}")
print(f"  R² (테스트): {r2_test_rf:.4f}")
print(f"  MAE (테스트): {mae_test_rf:.2f}%")
print(f"  RMSE (테스트): {rmse_test_rf:.2f}%")
print()

# 변수 중요도
rf_importance = pd.DataFrame({
    '변수': feature_columns,
    '중요도': rf_model.feature_importances_
}).sort_values('중요도', ascending=False)

print("변수 중요도 (Random Forest):")
print(rf_importance.to_string(index=False))
print()

# ===========================================================================
# 8. 모델 3: Gradient Boosting
# ===========================================================================
print("[8] 모델 3: Gradient Boosting...")
print("-" * 80)

gb_model = GradientBoostingRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)
gb_model.fit(X_train, y_train)

# 예측
y_train_pred_gb = gb_model.predict(X_train)
y_test_pred_gb = gb_model.predict(X_test)

# 평가
r2_train_gb = r2_score(y_train, y_train_pred_gb)
r2_test_gb = r2_score(y_test, y_test_pred_gb)
mae_test_gb = mean_absolute_error(y_test, y_test_pred_gb)
rmse_test_gb = np.sqrt(mean_squared_error(y_test, y_test_pred_gb))

print(f"  R² (훈련): {r2_train_gb:.4f}")
print(f"  R² (테스트): {r2_test_gb:.4f}")
print(f"  MAE (테스트): {mae_test_gb:.2f}%")
print(f"  RMSE (테스트): {rmse_test_gb:.2f}%")
print()

# ===========================================================================
# 9. 모델 비교
# ===========================================================================
print("[9] 모델 성능 비교...")
print("-" * 80)

model_comparison = pd.DataFrame({
    '모델': ['Linear Regression', 'Random Forest', 'Gradient Boosting'],
    'R²_훈련': [r2_train_lr, r2_train_rf, r2_train_gb],
    'R²_테스트': [r2_test_lr, r2_test_rf, r2_test_gb],
    'MAE': [mae_test_lr, mae_test_rf, mae_test_gb],
    'RMSE': [rmse_test_lr, rmse_test_rf, rmse_test_gb]
})

print(model_comparison.to_string(index=False))
print()

# 최고 성능 모델
best_model_idx = model_comparison['R²_테스트'].idxmax()
best_model_name = model_comparison.loc[best_model_idx, '모델']
best_r2 = model_comparison.loc[best_model_idx, 'R²_테스트']

print(f"최고 성능 모델: {best_model_name} (R² = {best_r2:.4f})")
print()

# ===========================================================================
# 10. 기존 분석과 비교
# ===========================================================================
print("[10] 기존 분석과 비교...")
print("-" * 80)

print("기존 분석 (2016-2020 데이터):")
print("  Linear Regression R² (테스트): -0.39")
print("  Random Forest R² (테스트): -8.29")
print("  Gradient Boosting R² (테스트): -146.68")
print()

print("최신 분석 (2022-2024 데이터):")
print(f"  Linear Regression R² (테스트): {r2_test_lr:.4f}")
print(f"  Random Forest R² (테스트): {r2_test_rf:.4f}")
print(f"  Gradient Boosting R² (테스트): {r2_test_gb:.4f}")
print()

# R² 개선 여부
if r2_test_lr > -0.39:
    improvement = r2_test_lr - (-0.39)
    print(f"✓ R² 개선: {improvement:.4f} ({improvement*100:.1f}%p 향상)")
else:
    decline = -0.39 - r2_test_lr
    print(f"✗ R² 하락: {decline:.4f} ({decline*100:.1f}%p 하락)")
print()

# ===========================================================================
# 11. 결과 저장
# ===========================================================================
print("[11] 결과 저장...")
print("-" * 80)

# 상관분석 결과
corr_df.to_csv(
    OUTPUT_DIR / "reanalysis_2022_2024_correlations.csv",
    index=False,
    encoding='utf-8-sig'
)
print("  저장: reanalysis_2022_2024_correlations.csv")

# 모델 성능 비교
model_comparison.to_csv(
    OUTPUT_DIR / "reanalysis_2022_2024_model_comparison.csv",
    index=False,
    encoding='utf-8-sig'
)
print("  저장: reanalysis_2022_2024_model_comparison.csv")

# 변수 중요도
rf_importance.to_csv(
    OUTPUT_DIR / "reanalysis_2022_2024_feature_importance.csv",
    index=False,
    encoding='utf-8-sig'
)
print("  저장: reanalysis_2022_2024_feature_importance.csv")

# 회귀 계수
coefficients.to_csv(
    OUTPUT_DIR / "reanalysis_2022_2024_coefficients.csv",
    index=False,
    encoding='utf-8-sig'
)
print("  저장: reanalysis_2022_2024_coefficients.csv")

print()

# ===========================================================================
# 12. 최종 인사이트
# ===========================================================================
print("=" * 80)
print("최종 인사이트")
print("=" * 80)
print()

print("1. 데이터 시차 문제 해결 효과")
print(f"   - 기존 (2016-2020): R² = -0.39 (설명력 없음)")
print(f"   - 최신 (2022-2024): R² = {r2_test_lr:.4f}")
if r2_test_lr > 0:
    print(f"   → 설명력 향상! MZ매출의 {r2_test_lr*100:.1f}% 설명 가능")
else:
    print(f"   → 여전히 설명력 부족 (시차 외 다른 요인 존재)")
print()

print("2. 주요 변수 (2022-2024 데이터)")
top_3 = rf_importance.head(3)
for idx, row in top_3.iterrows():
    corr_row = corr_df[corr_df['변수'] == row['변수']]
    if len(corr_row) > 0:
        corr_val = corr_row.iloc[0]['상관계수']
        print(f"   - {row['변수']}: 중요도 {row['중요도']:.4f}, 상관계수 {corr_val:.4f}")
print()

print("3. 결론")
if r2_test_lr > 0.1:
    print("   ✓ 데이터 시차 문제 해결로 설명력 향상")
    print("   ✓ 2022-2024 최신 데이터가 MZ매출과 관련성 있음")
else:
    print("   ✗ 시차 해결에도 설명력 여전히 낮음")
    print("   → SNS, 콘텐츠, 리뉴얼 등 측정 안 된 요인이 더 중요")
print()

print("=" * 80)
print("재분석 완료!")
print("=" * 80)
