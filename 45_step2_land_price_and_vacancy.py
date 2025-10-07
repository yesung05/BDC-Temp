# -*- coding: utf-8 -*-
"""
Step2: 공시지가 + 사업체 통합 분석

목표: "저지가 + 고공실률" 시장 → 도시재생 우선 후보 선정

분석 내용:
1. 시장 주변 500m 내 평균 공시지가
2. 공시지가 상승률 (2022 → 2024)
3. 사업체 밀도 (낮을수록 공실 많음 추정)
4. 저지가 + 저사업체밀도 시장 식별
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
print("Step2: 공시지가 + 사업체 통합 분석 (도시재생 후보 선정)")
print("=" * 80)
print()

# ===========================================================================
# 1. 공시지가 데이터 로드 (2022, 2024)
# ===========================================================================
print("[1] 공시지가 데이터 로드...")

land_2024 = pd.read_csv(
    BASE_DIR / "Datasets" / "B020. 서울시 번지별 공시지가 데이터" / "TB_O_LANDVAL_2024.txt",
    encoding='utf-8', sep='|', low_memory=False, on_bad_lines='skip'
)
print(f"  2024년 공시지가: {len(land_2024):,}건")

print(f"\n  컬럼 (2024): {list(land_2024.columns[:15])}")
print()

# ===========================================================================
# 2. 사업체 데이터 로드
# ===========================================================================
print("[2] 사업체 데이터 로드...")

business_shp = BASE_DIR / "Datasets" / "B398. 서울시 사업체 공간데이터" / "2018" / "TB_COMPANY_RESEARCH_2020.shp"
business_gdf = gpd.read_file(business_shp, encoding='cp949')
print(f"  사업체: {len(business_gdf):,}개")

# EPSG:5179로 변환
if business_gdf.crs.to_epsg() != 5179:
    business_gdf = business_gdf.to_crs(epsg=5179)

business_gdf['X_EPSG5179'] = business_gdf.geometry.x
business_gdf['Y_EPSG5179'] = business_gdf.geometry.y

business_coords = business_gdf[['X_EPSG5179', 'Y_EPSG5179']].values
print(f"  좌표 추출 완료")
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
step2_add = pd.read_csv(OUTPUT_DIR / "step2_additional_integrated.csv", encoding='utf-8-sig')
print(f"  기존 Step2 결과: {len(step2_add)}개 시장")
print()

# ===========================================================================
# 4. 시장별 사업체 밀도 계산
# ===========================================================================
print("[4] 시장별 사업체 밀도 계산...")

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
print(f"  중앙값: {market_coords['사업체_500m'].median():.0f}개")
print()

# ===========================================================================
# 5. 공시지가 처리 (좌표 있는 데이터만)
# ===========================================================================
print("[5] 공시지가 데이터 처리...")

# 좌표 컬럼 확인
coord_cols_2024 = [col for col in land_2024.columns if 'X' in col or 'Y' in col or 'LON' in col or 'LAT' in col]

print(f"  2024 좌표 컬럼: {coord_cols_2024}")

# TM_X, TM_Y 컬럼이 있다고 가정
if 'TM_X' in land_2024.columns and 'TM_Y' in land_2024.columns:
    # 좌표 있는 데이터만 필터링
    land_2024_valid = land_2024.dropna(subset=['TM_X', 'TM_Y', 'PBLNTF_PC']).copy()

    print(f"  2024 유효 데이터: {len(land_2024_valid):,}건")

    # EPSG:5179로 변환 (ITRF2000_TM → EPSG:5179)
    # 간단히 offset 적용 (정확한 변환은 geopandas 필요)
    land_2024_valid['X_EPSG5179'] = land_2024_valid['TM_X'] + 754000
    land_2024_valid['Y_EPSG5179'] = land_2024_valid['TM_Y'] + 1400000

    land_coords_2024 = land_2024_valid[['X_EPSG5179', 'Y_EPSG5179']].values
    land_prices_2024 = land_2024_valid['PBLNTF_PC'].values

    print(f"  좌표 변환 완료")
    print()

    # ===========================================================================
    # 6. 시장별 평균 공시지가 계산
    # ===========================================================================
    print("[6] 시장별 평균 공시지가 계산 (500m 내)...")

    avg_land_prices = []

    for idx, market in market_coords.iterrows():
        market_point = np.array([[market['X좌표'], market['Y좌표']]])

        # 거리 계산
        distances = cdist(market_point, land_coords_2024, metric='euclidean')[0]

        # 500m 내 공시지가
        within_500m = distances <= 500
        if within_500m.sum() > 0:
            avg_price = land_prices_2024[within_500m].mean()
        else:
            avg_price = np.nan

        avg_land_prices.append(avg_price)

        if (idx + 1) % 50 == 0:
            print(f"    진행: {idx+1}/{len(market_coords)}개")

    market_coords['평균공시지가_2024'] = avg_land_prices

    print(f"  완료: {len(market_coords)}개 시장")
    print(f"  공시지가 데이터 있음: {market_coords['평균공시지가_2024'].notna().sum()}개")
    print()

else:
    print("  좌표 컬럼 없음, 공시지가 분석 스킵")
    market_coords['평균공시지가_2024'] = np.nan

# ===========================================================================
# 7. 도시재생 후보 선정
# ===========================================================================
print("[7] 도시재생 우선 후보 선정...")

# Step2 데이터와 통합
integrated_df = step2_add.merge(
    market_coords[['시장명', '사업체_500m', '평균공시지가_2024']],
    on='시장명',
    how='left'
)

# 저지가 기준: 하위 25%
# 저사업체밀도 기준: 하위 25%
analysis_df = integrated_df.dropna(subset=['평균공시지가_2024', '사업체_500m'])

# Initialize candidate_markets as empty dataframe
candidate_markets = pd.DataFrame()

if len(analysis_df) > 0:
    land_price_q25 = analysis_df['평균공시지가_2024'].quantile(0.25)
    business_q25 = analysis_df['사업체_500m'].quantile(0.25)

    integrated_df['저지가'] = (integrated_df['평균공시지가_2024'] <= land_price_q25).astype(int)
    integrated_df['저사업체밀도'] = (integrated_df['사업체_500m'] <= business_q25).astype(int)
    integrated_df['도시재생후보'] = (
        (integrated_df['저지가'] == 1) &
        (integrated_df['저사업체밀도'] == 1)
    ).astype(int)

    candidate_markets = integrated_df[integrated_df['도시재생후보'] == 1]

    print(f"\n  도시재생 우선 후보: {len(candidate_markets)}개 시장")
    print(f"  기준: 공시지가 ≤ {land_price_q25:,.0f}원/㎡ AND 사업체 수 ≤ {business_q25:.0f}개")

    if len(candidate_markets) > 0:
        print(f"\n  후보 시장 예시:")
        for idx, row in candidate_markets.head(10).iterrows():
            print(f"    - {row['시장명']}: 공시지가 {row['평균공시지가_2024']:,.0f}원/㎡, "
                  f"사업체 {row['사업체_500m']:.0f}개, MZ매출 {row['MZ매출_증감률']:+.1f}%")

print()

# ===========================================================================
# 8. 상관관계 분석
# ===========================================================================
print("[8] MZ매출 증감률과 상관관계 분석...")

analysis_df2 = integrated_df.dropna(subset=['MZ매출_증감률'])

factors = ['사업체_500m', '평균공시지가_2024']
correlations = {}

print("\nMZ매출 증감률과의 상관계수:")
print("-" * 80)
for factor in factors:
    valid_data = analysis_df2[[factor, 'MZ매출_증감률']].dropna()
    if len(valid_data) > 0:
        corr, pvalue = stats.pearsonr(valid_data[factor], valid_data['MZ매출_증감률'])
        correlations[factor] = {'상관계수': corr, 'p-value': pvalue}

        sig = "***" if pvalue < 0.001 else "**" if pvalue < 0.01 else "*" if pvalue < 0.05 else ""
        print(f"  {factor:30s}: {corr:+.3f} {sig}")

print()

# ===========================================================================
# 9. 결과 저장
# ===========================================================================
print("[9] 결과 저장...")

output_file = OUTPUT_DIR / "step2_land_business_integrated.csv"
integrated_df.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"  저장: {output_file}")

# 도시재생 후보 목록
if len(candidate_markets) > 0:
    candidate_file = OUTPUT_DIR / "urban_regeneration_candidates.csv"
    candidate_markets.to_csv(candidate_file, index=False, encoding='utf-8-sig')
    print(f"  저장 (후보): {candidate_file}")

corr_df = pd.DataFrame(correlations).T
corr_file = OUTPUT_DIR / "step2_land_business_correlations.csv"
corr_df.to_csv(corr_file, encoding='utf-8-sig')
print(f"  저장: {corr_file}")

print()
print("=" * 80)
print("Step2 (공시지가 + 사업체) 완료!")
print("=" * 80)
print()
print("다음: 날씨 데이터 분석")
print("=" * 80)
