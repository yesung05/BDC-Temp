# -*- coding: utf-8 -*-
"""
Step2: 추가 외부 요인 분석 (따릉이, 사업체)

분석 내용:
1. 따릉이 자전거 정류장 접근성 (MZ세대 교통수단)
2. 사업체 업종 다양성 (전체 업종)
"""

import geopandas as gpd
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
OUTPUT_DIR = IDEAV2_DIR / "results" / "external_factors"

print("=" * 80)
print("Step2: 추가 외부 요인 분석 (따릉이, 사업체)")
print("=" * 80)
print()

# ===========================================================================
# 1. 따릉이 자전거 정류장 데이터 로드
# ===========================================================================
print("[1] 따릉이 정류장 데이터 로드...")

bike_shp = BASE_DIR / "Datasets" / "B408. 서울시 자전거 편의 시설 공간데이터" / "2019" / "TL_BCYCL_INFR_ST_2019.shp"
bike_gdf = gpd.read_file(bike_shp, encoding='cp949')
print(f"  따릉이 정류장: {len(bike_gdf)}개")

# EPSG:5179로 변환
if bike_gdf.crs.to_epsg() != 5179:
    bike_gdf = bike_gdf.to_crs(epsg=5179)

bike_gdf['X_EPSG5179'] = bike_gdf.geometry.x
bike_gdf['Y_EPSG5179'] = bike_gdf.geometry.y

bike_coords = bike_gdf[['X_EPSG5179', 'Y_EPSG5179']].values
print(f"  좌표 추출 완료")
print()

# ===========================================================================
# 2. 사업체 데이터 로드
# ===========================================================================
print("[2] 사업체 데이터 로드...")

business_shp = BASE_DIR / "Datasets" / "B398. 서울시 사업체 공간데이터" / "2020" / "TL_SCCO_CTPRVN_202004.shp"
if business_shp.exists():
    business_gdf = gpd.read_file(business_shp, encoding='cp949')
    print(f"  사업체: {len(business_gdf):,}개")

    # EPSG:5179로 변환
    if business_gdf.crs.to_epsg() != 5179:
        business_gdf = business_gdf.to_crs(epsg=5179)

    business_gdf['X_EPSG5179'] = business_gdf.geometry.x
    business_gdf['Y_EPSG5179'] = business_gdf.geometry.y

    business_coords = business_gdf[['X_EPSG5179', 'Y_EPSG5179']].values
    print(f"  좌표 추출 완료")

    # 업종 컬럼 확인
    print(f"  컬럼: {list(business_gdf.columns[:10])}")
else:
    print(f"  사업체 데이터 없음, 스킵")
    business_gdf = None

print()

# ===========================================================================
# 3. 시장 데이터 로드
# ===========================================================================
print("[3] 시장 데이터 로드...")

markets_df = pd.read_csv(PROCESSED_DIR / "traditional_markets_clean.csv", encoding='utf-8-sig')
market_coords = markets_df[['MarketName', 'X_UTMK', 'Y_UTMK']].dropna()
market_coords.columns = ['시장명', 'X좌표', 'Y좌표']
print(f"  시장: {len(market_coords)}개")

# 기존 통합 데이터
step2_univ = pd.read_csv(OUTPUT_DIR / "step2_university_integrated.csv", encoding='utf-8-sig')
print(f"  기존 Step2 결과: {len(step2_univ)}개 시장")
print()

# ===========================================================================
# 4. 시장별 따릉이 접근성 계산
# ===========================================================================
print("[4] 시장별 따릉이 접근성 계산...")

bike_500m_counts = []
bike_1km_counts = []
closest_bike_distances = []

for idx, market in market_coords.iterrows():
    market_point = np.array([[market['X좌표'], market['Y좌표']]])

    # 거리 계산
    distances = cdist(market_point, bike_coords, metric='euclidean')[0]

    # 500m/1km 내 따릉이 정류장 수
    bike_500m = (distances <= 500).sum()
    bike_1km = (distances <= 1000).sum()

    # 가장 가까운 정류장
    closest_bike_dist = distances.min()

    bike_500m_counts.append(bike_500m)
    bike_1km_counts.append(bike_1km)
    closest_bike_distances.append(closest_bike_dist)

    if (idx + 1) % 50 == 0:
        print(f"    진행: {idx+1}/{len(market_coords)}개")

market_coords['따릉이_500m'] = bike_500m_counts
market_coords['따릉이_1km'] = bike_1km_counts
market_coords['따릉이까지거리'] = closest_bike_distances

print(f"  완료: {len(market_coords)}개 시장")
print(f"  500m 내 따릉이 있음: {(market_coords['따릉이_500m'] > 0).sum()}개")
print(f"  1km 내 따릉이 있음: {(market_coords['따릉이_1km'] > 0).sum()}개")
print()

# 따릉이 접근성 점수
market_coords['따릉이거리점수'] = (1000 - market_coords['따릉이까지거리'].clip(0, 1000)) / 1000 * 100
market_coords['따릉이접근성점수'] = (
    market_coords['따릉이_500m'] * 60 +
    market_coords['따릉이_1km'] * 30 +
    market_coords['따릉이거리점수'] * 10
) / 100

# 정규화
max_score = market_coords['따릉이접근성점수'].max()
if max_score > 0:
    market_coords['따릉이접근성점수_정규화'] = (
        market_coords['따릉이접근성점수'] / max_score * 100
    ).round(1)

# ===========================================================================
# 5. 사업체 다양성 계산 (있는 경우)
# ===========================================================================
if business_gdf is not None:
    print("[5] 시장별 사업체 다양성 계산...")

    business_500m_counts = []

    for idx, market in market_coords.iterrows():
        market_point = np.array([[market['X좌표'], market['Y좌표']]])

        # 거리 계산
        distances = cdist(market_point, business_coords, metric='euclidean')[0]

        # 500m 내 사업체 수
        business_500m = (distances <= 500).sum()
        business_500m_counts.append(business_500m)

        if (idx + 1) % 50 == 0:
            print(f"    진행: {idx+1}/{len(market_coords)}개")

    market_coords['사업체_500m'] = business_500m_counts

    print(f"  완료: {len(market_coords)}개 시장")
    print(f"  평균 사업체 수: {market_coords['사업체_500m'].mean():.0f}개")
    print()

# ===========================================================================
# 6. Step2 데이터와 통합
# ===========================================================================
print("[6] Step2 데이터와 통합...")

cols_to_merge = ['시장명', '따릉이_500m', '따릉이_1km', '따릉이까지거리', '따릉이접근성점수_정규화']
if business_gdf is not None:
    cols_to_merge.append('사업체_500m')

integrated_df = step2_univ.merge(
    market_coords[cols_to_merge],
    on='시장명',
    how='left'
)

print(f"  통합 완료: {len(integrated_df)}개 시장")
print()

# ===========================================================================
# 7. 상관관계 분석
# ===========================================================================
print("[7] MZ매출 증감률과 상관관계 분석...")

analysis_df = integrated_df.dropna(subset=['MZ매출_증감률'])

factors = ['따릉이_500m', '따릉이접근성점수_정규화']
if business_gdf is not None:
    factors.append('사업체_500m')

correlations = {}

print("\nMZ매출 증감률과의 상관계수:")
print("-" * 80)
for factor in factors:
    if factor in analysis_df.columns:
        valid_data = analysis_df[[factor, 'MZ매출_증감률']].dropna()
        if len(valid_data) > 0:
            corr, pvalue = stats.pearsonr(valid_data[factor], valid_data['MZ매출_증감률'])
            correlations[factor] = {'상관계수': corr, 'p-value': pvalue}

            sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
            print(f"  {factor:30s}: {corr:+.3f} {sig}")

print()

# ===========================================================================
# 8. 결과 저장
# ===========================================================================
print("[8] 결과 저장...")

output_file = OUTPUT_DIR / "step2_additional_integrated.csv"
integrated_df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  저장: {output_file}")

corr_df = pd.DataFrame(correlations).T
corr_file = OUTPUT_DIR / "step2_additional_correlations.csv"
corr_df.to_csv(corr_file, encoding='utf-8-sig')
print(f"  저장: {corr_file}")

print()
print("=" * 80)
print("Step2 (추가 요인) 완료!")
print("=" * 80)
print()
print("다음: 날씨 데이터 및 공시지가 분석")
print("=" * 80)
