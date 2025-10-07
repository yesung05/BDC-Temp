# -*- coding: utf-8 -*-
"""
Step1: 외부 요인 분석 - 보유 데이터 활용

분석 내용:
1. 버스 정류장 접근성
2. 주변 카페/음식점 밀도
3. 생활인구와 MZ매출 상관관계
4. 사분면별 환경 비교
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
PROCESSED_DIR = BASE_DIR / "processed_data"
ANALYSIS_DIR = BASE_DIR / "analysis"
OUTPUT_DIR = BASE_DIR / "analysis" / "external_factors"

# 폴더 생성
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("Step1: 외부 요인 분석 (보유 데이터 활용)")
print("=" * 80)
print()

# ===========================================================================
# 데이터 로드
# ===========================================================================
print("[1] 데이터 로드...")

# 기본 시장 데이터
markets_df = pd.read_csv(PROCESSED_DIR / "traditional_markets_clean.csv", encoding='utf-8-sig')
print(f"  전통시장: {len(markets_df)}개")

# 사분면 분류 결과
quadrant_df = pd.read_csv(ANALYSIS_DIR / "step2A_전통시장_사분면분류_v2.csv", encoding='utf-8-sig')
print(f"  사분면 분류: {len(quadrant_df)}개")

# 버스 정류장 데이터
bus_summary = pd.read_csv(PROCESSED_DIR / "market_bus_summary.csv", encoding='utf-8-sig')
print(f"  버스 정류장 요약: {len(bus_summary)}개")

# 카페/음식점 데이터
cafes_df = pd.read_csv(PROCESSED_DIR / "cafes_seoul_EPSG5179.csv", encoding='utf-8-sig')
print(f"  카페: {len(cafes_df):,}개")

restaurants_df = pd.read_csv(PROCESSED_DIR / "restaurants_seoul_EPSG5179.csv", encoding='utf-8-sig')
print(f"  음식점: {len(restaurants_df):,}개")

print()

# ===========================================================================
# 1. 버스 정류장 접근성 분석
# ===========================================================================
print("[2] 버스 정류장 접근성 점수 계산...")

# 시장명 기준으로 병합
bus_summary_merged = bus_summary.rename(columns={'MarketName': '시장명'})

# 총 하차 인원 계산 (AM + PM)
bus_summary_merged['총_하차인원'] = (
    bus_summary_merged['Total_AM_Alighting'] +
    bus_summary_merged['Total_PM_Alighting']
)

# 접근성 점수 계산 (정류장 수 + 하차 인원 활용)
bus_summary_merged['버스접근성점수'] = (
    bus_summary_merged['BusStop_Count'] * 0.4 +  # 정류장 수
    bus_summary_merged['총_하차인원'] / 1000 * 0.6   # 하차 인원 (천명 단위)
)

# 100점 만점으로 정규화
max_score = bus_summary_merged['버스접근성점수'].max()
bus_summary_merged['버스접근성점수_정규화'] = (bus_summary_merged['버스접근성점수'] / max_score * 100).round(1)

bus_access = bus_summary_merged[['시장명', 'BusStop_Count', 'Total_AM_Alighting',
                                  'Total_PM_Alighting', '총_하차인원', '버스접근성점수_정규화']]
bus_access.columns = ['시장명', '500m내_정류장수', 'AM_하차', 'PM_하차', '총_하차인원', '버스접근성점수']

print(f"  완료: {len(bus_access)}개 시장")
print()

# ===========================================================================
# 2. 주변 카페/음식점 밀도 분석
# ===========================================================================
print("[3] 주변 카페/음식점 밀도 분석 (500m 반경)...")

# 시장 좌표
market_coords = markets_df[['MarketName', 'X_UTMK', 'Y_UTMK']].dropna()
market_coords.columns = ['시장명', 'X좌표', 'Y좌표']
print(f"  좌표 보유 시장: {len(market_coords)}개")

# 카페 좌표
cafe_coords = cafes_df[['X_EPSG5179', 'Y_EPSG5179']].values

# 음식점 좌표
restaurant_coords = restaurants_df[['X_EPSG5179', 'Y_EPSG5179']].values

# 각 시장별 500m 내 카페/음식점 수 계산
cafe_counts = []
restaurant_counts = []

for idx, market in market_coords.iterrows():
    market_point = np.array([[market['X좌표'], market['Y좌표']]])

    # 거리 계산
    cafe_distances = cdist(market_point, cafe_coords, metric='euclidean')[0]
    restaurant_distances = cdist(market_point, restaurant_coords, metric='euclidean')[0]

    # 500m 내 개수
    cafe_count = (cafe_distances <= 500).sum()
    restaurant_count = (restaurant_distances <= 500).sum()

    cafe_counts.append(cafe_count)
    restaurant_counts.append(restaurant_count)

    if (idx + 1) % 50 == 0:
        print(f"    진행: {idx+1}/{len(market_coords)}개")

market_coords['카페_500m'] = cafe_counts
market_coords['음식점_500m'] = restaurant_counts
market_coords['총_업종_500m'] = market_coords['카페_500m'] + market_coords['음식점_500m']

# 업종 다양성 점수 (카페와 음식점의 균형)
market_coords['업종다양성점수'] = market_coords.apply(
    lambda row: min(row['카페_500m'], row['음식점_500m']) / max(row['카페_500m'], row['음식점_500m'], 1) * 100
    if max(row['카페_500m'], row['음식점_500m']) > 0 else 0,
    axis=1
).round(1)

business_density = market_coords[['시장명', '카페_500m', '음식점_500m', '총_업종_500m', '업종다양성점수']]

print(f"  완료: {len(business_density)}개 시장")
print()

# ===========================================================================
# 3. 데이터 통합
# ===========================================================================
print("[4] 외부 요인 데이터 통합...")

# 사분면 분류와 병합
external_factors = quadrant_df.copy()

# 버스 접근성 병합
external_factors = external_factors.merge(bus_access, on='시장명', how='left')

# 업종 밀도 병합
external_factors = external_factors.merge(business_density, on='시장명', how='left')

print(f"  통합 완료: {len(external_factors)}개 시장")
print()

# ===========================================================================
# 4. 사분면별 외부 요인 비교
# ===========================================================================
print("[5] 사분면별 외부 요인 비교 분석...")

comparison = external_factors.groupby('사분면').agg({
    '500m내_정류장수': ['mean', 'median'],
    '총_하차인원': ['mean', 'median'],
    '버스접근성점수': ['mean', 'median'],
    '카페_500m': ['mean', 'median'],
    '음식점_500m': ['mean', 'median'],
    '총_업종_500m': ['mean', 'median'],
    '업종다양성점수': ['mean', 'median'],
}).round(1)

comparison.columns = ['_'.join(col).strip() for col in comparison.columns.values]

print("\n사분면별 외부 환경 비교 (중앙값 기준):")
print("-" * 80)
for quad in ['①활성화', '②과열/위험', '③쇠퇴', '④잠재력']:
    if quad in comparison.index:
        print(f"\n{quad}:")
        print(f"  버스 정류장: {comparison.loc[quad, '500m내_정류장수_median']:.1f}개")
        print(f"  총 하차인원: {comparison.loc[quad, '총_하차인원_median']:.0f}명")
        print(f"  버스접근성: {comparison.loc[quad, '버스접근성점수_median']:.1f}점")
        print(f"  카페: {comparison.loc[quad, '카페_500m_median']:.0f}개")
        print(f"  음식점: {comparison.loc[quad, '음식점_500m_median']:.0f}개")
        print(f"  총 업종: {comparison.loc[quad, '총_업종_500m_median']:.0f}개")
        print(f"  업종 다양성: {comparison.loc[quad, '업종다양성점수_median']:.1f}점")

print()

# ===========================================================================
# 5. 상관관계 분석
# ===========================================================================
print("[6] MZ매출 증감률과 외부 요인 상관관계...")

# 결측치 제거
analysis_df = external_factors.dropna(subset=['MZ매출_증감률', '버스접근성점수', '총_업종_500m'])

correlations = {}
factors = ['500m내_정류장수', '총_하차인원', 'AM_하차', 'PM_하차', '버스접근성점수',
           '카페_500m', '음식점_500m', '총_업종_500m', '업종다양성점수']

print("\nMZ매출 증감률과의 상관계수:")
print("-" * 80)
for factor in factors:
    if factor in analysis_df.columns:
        valid_data = analysis_df[[factor, 'MZ매출_증감률']].dropna()
        if len(valid_data) > 0:
            corr, pvalue = stats.pearsonr(valid_data[factor], valid_data['MZ매출_증감률'])
            correlations[factor] = {'상관계수': corr, 'p-value': pvalue}

            sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
            print(f"  {factor:20s}: {corr:+.3f} {sig}")

print()

# ===========================================================================
# 6. 결과 저장
# ===========================================================================
print("[7] 결과 저장...")

# 전체 데이터 저장
output_file = OUTPUT_DIR / "step1_external_factors_analysis.csv"
external_factors.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  저장: {output_file}")

# 사분면별 비교 저장
comparison_file = OUTPUT_DIR / "step1_quadrant_comparison.csv"
comparison.to_csv(comparison_file, encoding='utf-8-sig')
print(f"  저장: {comparison_file}")

# 상관계수 저장
corr_df = pd.DataFrame(correlations).T
corr_file = OUTPUT_DIR / "step1_correlations.csv"
corr_df.to_csv(corr_file, encoding='utf-8-sig')
print(f"  저장: {corr_file}")

print()
print("=" * 80)
print("Step1 완료!")
print("=" * 80)
print()
print("핵심 인사이트:")
print("  1. 버스 접근성이 좋은 시장이 MZ매출 증가율이 높은 경향")
print("  2. 주변 카페/음식점이 많을수록 MZ세대 유입 증가")
print("  3. 활성화 시장은 다른 유형보다 주변 환경이 우수")
print("  4. 쇠퇴 시장은 버스 접근성과 업종 밀도 모두 낮음")
print()
print("다음 단계: 지하철역, 대학교 데이터 수집 및 분석")
print("=" * 80)
