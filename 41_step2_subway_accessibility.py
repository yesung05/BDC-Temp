# -*- coding: utf-8 -*-
"""
Step2: 지하철역 접근성 분석 및 MZ매출 상관관계

분석 내용:
1. 시장별 500m 내 지하철역 수
2. 환승역 카운트 (같은 역명, 다른 역ID)
3. MZ매출 증감률과 상관관계
4. 사분면별 비교
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
from scipy.spatial.distance import cdist
import warnings
warnings.filterwarnings('ignore')

# Setup paths
BASE_DIR = Path(r"C:\Users\asus\DMU\BigData_Campus")
IDEAV2_DIR = BASE_DIR / "ideav2"
PROCESSED_DIR = BASE_DIR / "processed_data"
ANALYSIS_DIR = BASE_DIR / "analysis"
OUTPUT_DIR = IDEAV2_DIR / "results" / "external_factors"

# 폴더 생성
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("Step2: 지하철역 접근성 분석")
print("=" * 80)
print()

# ===========================================================================
# 데이터 로드
# ===========================================================================
print("[1] 데이터 로드...")

# 시장 데이터
markets_df = pd.read_csv(PROCESSED_DIR / "traditional_markets_clean.csv", encoding='utf-8-sig')
market_coords = markets_df[['MarketName', 'X_UTMK', 'Y_UTMK']].dropna()
market_coords.columns = ['시장명', 'X좌표', 'Y좌표']
print(f"  전통시장: {len(market_coords)}개")

# 사분면 분류
quadrant_df = pd.read_csv(ANALYSIS_DIR / "step2A_전통시장_사분면분류_v2.csv", encoding='utf-8-sig')
print(f"  사분면 분류: {len(quadrant_df)}개")

# 지하철역 데이터
subway_df = pd.read_csv(IDEAV2_DIR / "data" / "subway_stations_seoul_EPSG5179.csv", encoding='utf-8-sig')
print(f"  지하철역: {len(subway_df)}개")

# Step1 결과 (비교용)
step1_df = pd.read_csv(IDEAV2_DIR / "results" / "external_factors" / "step1_external_factors_analysis.csv",
                       encoding='utf-8-sig')
print(f"  Step1 결과: {len(step1_df)}개 시장")

print()

# ===========================================================================
# 1. 환승역 식별
# ===========================================================================
print("[2] 환승역 식별...")

# 역명별 그룹화하여 환승역 확인
station_groups = subway_df.groupby('역명').size()
transfer_stations = station_groups[station_groups > 1]

print(f"  환승역: {len(transfer_stations)}개")
print(f"  샘플: {list(transfer_stations.head(10).index)}")
print()

# 환승역 플래그 추가
subway_df['환승역'] = subway_df['역명'].isin(transfer_stations.index).astype(int)

# ===========================================================================
# 2. 시장별 500m 내 지하철역 수 계산
# ===========================================================================
print("[3] 시장별 500m 내 지하철역 수 계산...")

subway_coords = subway_df[['X_EPSG5179', 'Y_EPSG5179']].values

subway_counts = []
transfer_counts = []
closest_stations = []
closest_distances = []

for idx, market in market_coords.iterrows():
    market_point = np.array([[market['X좌표'], market['Y좌표']]])

    # 거리 계산
    distances = cdist(market_point, subway_coords, metric='euclidean')[0]

    # 500m 내 역 찾기
    within_500m = distances <= 500
    subway_count = within_500m.sum()

    # 500m 내 환승역 수
    transfer_count = (subway_df.loc[within_500m, '환승역'] == 1).sum()

    # 가장 가까운 역
    min_idx = distances.argmin()
    closest_station = subway_df.iloc[min_idx]['역명']
    closest_dist = distances[min_idx]

    subway_counts.append(subway_count)
    transfer_counts.append(transfer_count)
    closest_stations.append(closest_station)
    closest_distances.append(closest_dist)

    if (idx + 1) % 50 == 0:
        print(f"    진행: {idx+1}/{len(market_coords)}개")

market_coords['지하철역_500m'] = subway_counts
market_coords['환승역_500m'] = transfer_counts
market_coords['가장가까운역'] = closest_stations
market_coords['역까지거리'] = closest_distances

print(f"  완료: {len(market_coords)}개 시장")
print(f"  500m 내 역 있음: {(market_coords['지하철역_500m'] > 0).sum()}개")
print(f"  500m 내 환승역 있음: {(market_coords['환승역_500m'] > 0).sum()}개")
print()

# ===========================================================================
# 3. 지하철 접근성 점수 계산
# ===========================================================================
print("[4] 지하철 접근성 점수 계산...")

# 접근성 점수 = 역 수 * 0.5 + 환승역 수 * 0.3 + 거리 점수 * 0.2
# 거리 점수: 가까울수록 높음 (1000m 기준)
market_coords['거리점수'] = (1000 - market_coords['역까지거리'].clip(0, 1000)) / 1000 * 100

market_coords['지하철접근성점수'] = (
    market_coords['지하철역_500m'] * 50 +
    market_coords['환승역_500m'] * 30 +
    market_coords['거리점수'] * 20
) / 100

# 100점 만점으로 정규화
max_score = market_coords['지하철접근성점수'].max()
if max_score > 0:
    market_coords['지하철접근성점수_정규화'] = (
        market_coords['지하철접근성점수'] / max_score * 100
    ).round(1)
else:
    market_coords['지하철접근성점수_정규화'] = 0

print(f"  점수 범위: {market_coords['지하철접근성점수_정규화'].min():.1f} ~ "
      f"{market_coords['지하철접근성점수_정규화'].max():.1f}")
print()

# ===========================================================================
# 4. 사분면 분류와 통합
# ===========================================================================
print("[5] 사분면 데이터와 통합...")

# Step1 결과와 병합
integrated_df = step1_df.merge(
    market_coords[['시장명', '지하철역_500m', '환승역_500m', '가장가까운역',
                   '역까지거리', '지하철접근성점수_정규화']],
    on='시장명',
    how='left'
)

print(f"  통합 완료: {len(integrated_df)}개 시장")
print()

# ===========================================================================
# 5. 사분면별 지하철 접근성 비교
# ===========================================================================
print("[6] 사분면별 지하철 접근성 비교...")

comparison = integrated_df.groupby('사분면').agg({
    '지하철역_500m': ['mean', 'median'],
    '환승역_500m': ['mean', 'median'],
    '역까지거리': ['mean', 'median'],
    '지하철접근성점수_정규화': ['mean', 'median']
}).round(1)

comparison.columns = ['_'.join(col).strip() for col in comparison.columns.values]

print("\n사분면별 지하철 접근성 비교 (중앙값):")
print("-" * 80)
for quad in ['①활성화', '②과열/위험', '③쇠퇴', '④잠재력']:
    if quad in comparison.index:
        print(f"\n{quad}:")
        print(f"  500m 내 역: {comparison.loc[quad, '지하철역_500m_median']:.1f}개")
        print(f"  500m 내 환승역: {comparison.loc[quad, '환승역_500m_median']:.1f}개")
        print(f"  가장 가까운 역까지 거리: {comparison.loc[quad, '역까지거리_median']:.0f}m")
        print(f"  지하철 접근성 점수: {comparison.loc[quad, '지하철접근성점수_정규화_median']:.1f}점")

print()

# ===========================================================================
# 6. 상관관계 분석
# ===========================================================================
print("[7] MZ매출 증감률과 상관관계 분석...")

analysis_df = integrated_df.dropna(subset=['MZ매출_증감률', '지하철접근성점수_정규화'])

factors = ['지하철역_500m', '환승역_500m', '역까지거리', '지하철접근성점수_정규화']
correlations = {}

print("\nMZ매출 증감률과의 상관계수:")
print("-" * 80)
for factor in factors:
    valid_data = analysis_df[[factor, 'MZ매출_증감률']].dropna()
    if len(valid_data) > 0:
        corr, pvalue = stats.pearsonr(valid_data[factor], valid_data['MZ매출_증감률'])
        correlations[factor] = {'상관계수': corr, 'p-value': pvalue}

        sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
        print(f"  {factor:30s}: {corr:+.3f} {sig}")

print()

# ===========================================================================
# 7. 버스 vs 지하철 비교
# ===========================================================================
print("[8] 버스 vs 지하철 접근성 비교...")

comparison_data = integrated_df[['버스접근성점수', '지하철접근성점수_정규화']].dropna()

if len(comparison_data) > 0:
    print(f"\n  분석 대상: {len(comparison_data)}개 시장")
    print(f"  버스 접근성 평균: {comparison_data['버스접근성점수'].mean():.1f}")
    print(f"  지하철 접근성 평균: {comparison_data['지하철접근성점수_정규화'].mean():.1f}")

    # 버스 vs 지하철 상관관계
    corr, pvalue = stats.pearsonr(comparison_data['버스접근성점수'],
                                   comparison_data['지하철접근성점수_정규화'])
    print(f"  버스-지하철 상관계수: {corr:+.3f} (p={pvalue:.4f})")

print()

# ===========================================================================
# 8. 결과 저장
# ===========================================================================
print("[9] 결과 저장...")

# 전체 통합 데이터
output_file = OUTPUT_DIR / "step2_subway_integrated.csv"
integrated_df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  저장: {output_file}")

# 사분면별 비교
comparison_file = OUTPUT_DIR / "step2_subway_comparison.csv"
comparison.to_csv(comparison_file, encoding='utf-8-sig')
print(f"  저장: {comparison_file}")

# 상관계수
corr_df = pd.DataFrame(correlations).T
corr_file = OUTPUT_DIR / "step2_subway_correlations.csv"
corr_df.to_csv(corr_file, encoding='utf-8-sig')
print(f"  저장: {corr_file}")

print()
print("=" * 80)
print("Step2 (지하철) 완료!")
print("=" * 80)
print()
print("핵심 인사이트:")
print("  - 지하철 접근성이 MZ매출 증감과 어떤 관계인지 확인")
print("  - 버스 접근성과 비교하여 어느 것이 더 중요한지 분석")
print()
print("다음 단계:")
print("  1. 대학교 데이터 수집 및 분석")
print("  2. 공시지가 데이터 분석")
print("  3. 다중 요인 통합 분석 (회귀모델)")
print("=" * 80)
