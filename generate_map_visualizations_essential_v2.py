"""
서울지도 기반 필수 시각화 3종 v2
자치구 경계선 포함
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Circle
import geopandas as gpd
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "results" / "external_factors"
MARKET_DATA = BASE_DIR.parent / "Datasets" / "전통시장 데이터" / "서울시 전통시장 현황 20250731_UTMK.csv"
EMD_SHP = BASE_DIR / "Map" / "EMD.shp"
OUTPUT_DIR = BASE_DIR / "visualizations" / "maps_essential_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("서울지도 기반 필수 시각화 3종 v2 (자치구 경계 포함)")
print("="*80)
print()

# ===========================================================================
# 데이터 로드
# ===========================================================================
print("데이터 로딩...")

# 분석 결과 데이터 (327개 시장)
df_analysis = pd.read_csv(DATA_DIR / "step1_external_factors_analysis.csv", encoding='utf-8-sig')

# 전통시장 전체 데이터 (좌표 포함, 433개)
df_markets_full = pd.read_csv(MARKET_DATA, encoding='utf-8-sig')

# 조인
df_merged = df_analysis.merge(
    df_markets_full[['시장명', 'X', 'Y', '자치구']],
    on='시장명',
    how='left'
)

# 행정동 경계 데이터 (EMD)
gdf_emd = gpd.read_file(EMD_SHP, encoding='cp949')

# 서울시만 필터링
gdf_emd_seoul = gdf_emd[gdf_emd['EMD_CD'].astype(str).str.startswith('11')].copy()

# 좌표계 변환 (UTMK, EPSG:5179로)
if gdf_emd_seoul.crs.to_epsg() != 5179:
    gdf_emd_seoul = gdf_emd_seoul.to_crs(epsg=5179)

# 자치구 경계 생성 (행정동을 dissolve)
gdf_emd_seoul['GU_CD'] = gdf_emd_seoul['EMD_CD'].astype(str).str[:5]

# 자치구명 매핑
gu_names = {
    '11110': '종로구', '11140': '중구', '11170': '용산구', '11200': '성동구',
    '11215': '광진구', '11230': '동대문구', '11260': '중랑구', '11290': '성북구',
    '11305': '강북구', '11320': '도봉구', '11350': '노원구', '11380': '은평구',
    '11410': '서대문구', '11440': '마포구', '11470': '양천구', '11500': '강서구',
    '11530': '구로구', '11545': '금천구', '11560': '영등포구', '11590': '동작구',
    '11620': '관악구', '11650': '서초구', '11680': '강남구', '11710': '송파구',
    '11740': '강동구'
}

gdf_emd_seoul['GU_NM'] = gdf_emd_seoul['GU_CD'].map(gu_names)

# 자치구 경계 생성
gdf_gu = gdf_emd_seoul.dissolve(by='GU_NM', as_index=False)
gdf_gu['centroid'] = gdf_gu.geometry.centroid

print(f"분석 대상 시장: {len(df_analysis)}개")
print(f"좌표 매칭 성공: {df_merged['X'].notna().sum()}개")
print(f"행정동 수: {len(gdf_emd_seoul)}개")
print(f"자치구 수: {len(gdf_gu)}개")
print()

# ===========================================================================
# MAP 1. 서울시 전통시장 4분면 분류 지도
# ===========================================================================
print("[MAP 1] 서울시 전통시장 4분면 분류 지도...")

fig, ax = plt.subplots(figsize=(16, 14))

# 배경: 자치구 경계 (연한 회색)
gdf_gu.boundary.plot(ax=ax, linewidth=1.5, edgecolor='gray', alpha=0.7)
gdf_gu.plot(ax=ax, color='white', alpha=0.3, edgecolor='gray', linewidth=0.5)

# 자치구명 표시
for idx, row in gdf_gu.iterrows():
    ax.text(row['centroid'].x, row['centroid'].y, row['GU_NM'],
           fontsize=8, ha='center', va='center', color='gray', alpha=0.6,
           fontweight='bold')

# 사분면별 색상
quad_colors = {
    '①활성화': '#4CAF50',
    '②과열/위험': '#FF9800',
    '③쇠퇴': '#F44336',
    '④잠재력': '#2196F3'
}

# 사분면별 플롯
for quad, color in quad_colors.items():
    df_quad = df_merged[df_merged['사분면'] == quad]
    ax.scatter(df_quad['X'], df_quad['Y'],
              c=color, s=100, alpha=0.8, edgecolors='black', linewidth=0.8,
              label=f'{quad} ({len(df_quad)}개)', zorder=5)

ax.set_xlabel('X 좌표 (UTMK)', fontsize=13, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=13, fontweight='bold')
ax.set_title('서울시 전통시장 4분면 분류 지도 (327개)\n색상 = 활성화 단계, 회색 경계 = 자치구',
            fontsize=16, fontweight='bold', pad=20)
ax.legend(fontsize=12, loc='upper right', framealpha=0.95, edgecolor='black')
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위 조정
bounds = gdf_gu.total_bounds
x_margin = (bounds[2] - bounds[0]) * 0.05
y_margin = (bounds[3] - bounds[1]) * 0.05
ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP1_4분면_분류_지도_v2.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP1_4분면_분류_지도_v2.png")
print()

# ===========================================================================
# MAP 2. 자치구별 MZ매출 증감률 히트맵
# ===========================================================================
print("[MAP 2] 자치구별 MZ매출 증감률 히트맵...")

# 자치구별 평균 MZ매출 증감률 계산
df_gu_stats = df_merged.groupby('자치구').agg({
    'MZ매출_증감률': 'mean',
    'X': 'mean',
    'Y': 'mean',
    '시장명': 'count'
}).reset_index()
df_gu_stats.rename(columns={'시장명': '시장수'}, inplace=True)

# geopandas와 조인
gdf_gu_merged = gdf_gu.merge(df_gu_stats, left_on='GU_NM', right_on='자치구', how='left')

fig, ax = plt.subplots(figsize=(16, 14))

# 자치구 경계 배경
gdf_gu.boundary.plot(ax=ax, linewidth=1.5, edgecolor='black', alpha=0.8)

# MZ매출 증감률로 색상 표시
gdf_gu_merged.plot(column='MZ매출_증감률', ax=ax, cmap='RdYlGn',
                   legend=True, alpha=0.7, edgecolor='black', linewidth=1.5,
                   vmin=-50, vmax=50,
                   legend_kwds={'label': 'MZ매출 증감률 (%)', 'orientation': 'vertical'})

# 자치구명과 통계 표시
for idx, row in gdf_gu_merged.iterrows():
    if pd.notna(row['MZ매출_증감률']):
        text = f"{row['GU_NM']}\n{row['MZ매출_증감률']:.1f}%\n({int(row['시장수'])}개)"
        ax.text(row['centroid'].x, row['centroid'].y, text,
               fontsize=8, ha='center', va='center',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='black'))

ax.set_xlabel('X 좌표 (UTMK)', fontsize=13, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=13, fontweight='bold')
ax.set_title('자치구별 MZ매출 증감률 히트맵\n색상 = 평균 증감률, 숫자 = 시장 수',
            fontsize=16, fontweight='bold', pad=20)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위
ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP2_자치구별_MZ매출증감률_v2.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP2_자치구별_MZ매출증감률_v2.png")
print()

# ===========================================================================
# MAP 3. 대표 사례 4개 시장 위치
# ===========================================================================
print("[MAP 3] 대표 사례 4개 시장 위치...")

# 그래프 설정
fig, ax = plt.subplots(figsize=(16, 14))

# 배경: 자치구 경계
gdf_gu.boundary.plot(ax=ax, linewidth=1.5, edgecolor='gray', alpha=0.7)
gdf_gu.plot(ax=ax, color='white', alpha=0.2, edgecolor='gray', linewidth=0.5)

# 전체 시장 배경
ax.scatter(df_merged['X'], df_merged['Y'],
           c='lightgray', s=40, alpha=0.4, edgecolors='none', zorder=1)

# 대표 사례 4개 시장 및 주석 위치 정의
# 각 시장의 주석 박스 위치(offset)를 (x, y) 좌표로 미리 지정합니다.
representative_markets = {
    '봉천중앙': {'quad': '①활성화', 'color': '#4CAF50', 'offset': (30, 30), 'ha': 'left', 'va': 'bottom'},
    '까치산': {'quad': '②과열/위험', 'color': '#FF9800', 'offset': (30, -30), 'ha': 'left', 'va': 'top'},
    '남이동길': {'quad': '③쇠퇴', 'color': '#F44336', 'offset': (-30, -30), 'ha': 'right', 'va': 'top'},
    '중곡제일': {'quad': '④잠재력', 'color': '#2196F3', 'offset': (-30, 30), 'ha': 'right', 'va': 'bottom'}
}

legend_elements = []

from matplotlib.patches import Patch

for market_keyword, market_info in representative_markets.items():
    quad = market_info['quad']
    color = market_info['color']
    offset = market_info['offset'] # 개별 offset 값을 가져옵니다.

    df_rep = df_merged[df_merged['시장명'].str.contains(market_keyword, na=False)]

    if len(df_rep) > 0:
        for idx, row in df_rep.iterrows():
            ha, va = market_info['ha'], market_info['va']
            # 시장 위치 표시 (별 모양 마커)
            ax.scatter(row['X'], row['Y'],
                       c=color, s=1000, alpha=0.9, edgecolors='black', linewidth=3,
                       marker='*', zorder=10)

            # 500m 버퍼 표시 (원)
            circle = Circle((row['X'], row['Y']), 500,
                            color=color, alpha=0.15, linewidth=2,
                            linestyle='--', fill=True, zorder=5)
            ax.add_patch(circle)

            # 시장 이름과 정보 텍스트
            info_text = f"{row['시장명']}\n{quad}\n점포: {row['점포_증감률']:.1f}%\nMZ: {row['MZ매출_증감률']:.1f}%"

            # 주석(annotate)을 추가할 때, 미리 정의한 offset 값을 사용합니다.
            ax.annotate(info_text,
                        (row['X'], row['Y']),
                        xytext=offset,
                        textcoords='offset points',
                        fontsize=30, fontweight='bold',
                        ha=ha, # 수평 정렬
                        va=va, # 수직 정렬
                        bbox=dict(boxstyle='round,pad=0.6', facecolor=color, alpha=0.9, edgecolor='black', linewidth=2),
                        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3', lw=2))

    # 범례 요소 추가
    legend_elements.append(Patch(facecolor=color, edgecolor='black', label=f'{quad}'))

# 그래프 스타일 및 레이블 설정
ax.set_xlabel('X 좌표 (UTMK)', fontsize=13, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=13, fontweight='bold')
ax.set_title('대표 사례 4개 시장 위치 및 500m 영향권\n별 = 대표 시장, 점선 원 = 500m 버퍼',
             fontsize=16, fontweight='bold', pad=20)
ax.legend(handles=legend_elements, fontsize=12, loc='upper right', framealpha=0.95, edgecolor='black')
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위 설정
ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)

# 레이아웃 조정 및 저장
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP3_대표사례_4개시장_v2_adjusted.png', dpi=300, bbox_inches='tight')
plt.close()

print(f"   저장: MAP3_대표사례_4개시장_v2_adjusted.png")
print()

# ===========================================================================
# 완료
# ===========================================================================
print("="*80)
print("필수 3종 서울지도 시각화 v2 완료!")
print("="*80)
print()
print(f"저장 위치: {OUTPUT_DIR}")
print()
print("생성된 파일:")
print("  - MAP1_4분면_분류_지도_v2.png")
print("  - MAP2_자치구별_MZ매출증감률_v2.png")
print("  - MAP3_대표사례_4개시장_v2.png")
