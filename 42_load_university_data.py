# -*- coding: utf-8 -*-
"""
Step2: 대학교 데이터 로드 및 확인

데이터 출처: B439. 서울시 대학교 공간데이터 (2020)
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Setup paths
BASE_DIR = Path(r"C:\Users\asus\DMU\BigData_Campus")
DATASET_DIR = BASE_DIR / "Datasets" / "B439. 서울시 대학교 공간데이터" / "2020"
OUTPUT_DIR = BASE_DIR / "ideav2" / "data"

# 폴더 생성
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("대학교 데이터 로드 및 확인")
print("=" * 80)
print()

# 1. Shapefile 로드
print("[1] Shapefile 로드...")
shp_file = DATASET_DIR / "TL_UNIV_2020.shp"

gdf = gpd.read_file(shp_file, encoding='cp949')
print(f"  대학교 수: {len(gdf)}개")
print()

# 2. 데이터 구조 확인
print("[2] 데이터 구조 확인...")
print(f"\n컬럼: {list(gdf.columns)}")
print(f"\nCRS (좌표계): {gdf.crs}")
print()

# 3. 샘플 데이터 확인
print("[3] 샘플 데이터 (처음 10개):")
print(gdf.head(10))
print()

# 4. 좌표 추출
print("[4] 좌표 추출...")

# Geometry에서 X, Y 좌표 추출
gdf['X_coord'] = gdf.geometry.x
gdf['Y_coord'] = gdf.geometry.y

print(f"  X 좌표 범위: {gdf['X_coord'].min():.2f} ~ {gdf['X_coord'].max():.2f}")
print(f"  Y 좌표 범위: {gdf['Y_coord'].min():.2f} ~ {gdf['Y_coord'].max():.2f}")
print()

# 5. 대학교 유형 확인
print("[5] 대학교 유형별 분포:")
if '대학구분' in gdf.columns:
    type_counts = gdf['대학구분'].value_counts()
    for univ_type, count in type_counts.items():
        print(f"  {univ_type}: {count}개")
elif 'UNIV_SE' in gdf.columns:
    type_counts = gdf['UNIV_SE'].value_counts()
    for univ_type, count in type_counts.items():
        print(f"  {univ_type}: {count}개")
print()

# 6. EPSG:5179 (UTMK)로 변환
print("[6] 좌표계 변환...")

if gdf.crs.to_epsg() != 5179:
    gdf_5179 = gdf.to_crs(epsg=5179)
    print(f"  좌표계 변환: {gdf.crs} → EPSG:5179")
else:
    gdf_5179 = gdf.copy()
    print(f"  이미 EPSG:5179")

# 좌표 재추출
gdf_5179['X_EPSG5179'] = gdf_5179.geometry.x
gdf_5179['Y_EPSG5179'] = gdf_5179.geometry.y

print(f"  X 좌표 (EPSG:5179): {gdf_5179['X_EPSG5179'].min():.2f} ~ {gdf_5179['X_EPSG5179'].max():.2f}")
print(f"  Y 좌표 (EPSG:5179): {gdf_5179['Y_EPSG5179'].min():.2f} ~ {gdf_5179['Y_EPSG5179'].max():.2f}")
print()

# 7. 컬럼명 정리
print("[7] 컬럼명 정리...")
print(f"  원본 컬럼: {list(gdf_5179.columns)}")

# 주요 컬럼 확인
if 'UNIV_NM' in gdf_5179.columns:
    univ_name_col = 'UNIV_NM'
elif '대학명' in gdf_5179.columns:
    univ_name_col = '대학명'
else:
    univ_name_col = gdf_5179.columns[0]

if 'UNIV_SE' in gdf_5179.columns:
    univ_type_col = 'UNIV_SE'
elif '대학구분' in gdf_5179.columns:
    univ_type_col = '대학구분'
else:
    univ_type_col = None

# 정리된 DataFrame 생성
if univ_type_col:
    univ_clean = pd.DataFrame({
        '대학명': gdf_5179[univ_name_col],
        '대학구분': gdf_5179[univ_type_col],
        'X_EPSG5179': gdf_5179['X_EPSG5179'],
        'Y_EPSG5179': gdf_5179['Y_EPSG5179']
    })
else:
    univ_clean = pd.DataFrame({
        '대학명': gdf_5179[univ_name_col],
        'X_EPSG5179': gdf_5179['X_EPSG5179'],
        'Y_EPSG5179': gdf_5179['Y_EPSG5179']
    })

# 중복 제거 (같은 대학의 여러 건물일 수 있음)
univ_clean_unique = univ_clean.drop_duplicates(subset=['대학명'])

print(f"  정리된 데이터: {len(univ_clean)}개 (중복 포함)")
print(f"  고유 대학: {len(univ_clean_unique)}개")
print(f"  컬럼: {list(univ_clean.columns)}")
print(f"\n샘플:")
print(univ_clean.head(10))
print()

# 8. 저장
print("[8] 저장...")

# 전체 데이터 (건물별)
output_file_all = OUTPUT_DIR / "universities_seoul_EPSG5179_all.csv"
univ_clean.to_csv(output_file_all, index=False, encoding='utf-8-sig')
print(f"  저장 (전체): {output_file_all}")

# 고유 대학만
output_file_unique = OUTPUT_DIR / "universities_seoul_EPSG5179.csv"
univ_clean_unique.to_csv(output_file_unique, index=False, encoding='utf-8-sig')
print(f"  저장 (고유): {output_file_unique}")

print()
print("=" * 80)
print("완료!")
print("=" * 80)
print()
print("다음 단계:")
print("  1. 시장별 500m/1km 내 대학교 수 계산")
print("  2. 대학 유형별 분류 (종합대, 전문대 등)")
print("  3. MZ매출 증감률과 상관관계 분석")
print("=" * 80)
