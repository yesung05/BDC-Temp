"""
서울지도 기반 선택 시각화 3종
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Circle
import geopandas as gpd
from pathlib import Path
from scipy.stats import gaussian_kde

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "results" / "external_factors"
MARKET_DATA = BASE_DIR.parent / "Datasets" / "전통시장 데이터" / "서울시 전통시장 현황 20250731_UTMK.csv"
UNIV_SHP = BASE_DIR.parent / "Datasets" / "B439. 서울시 대학교 공간데이터" / "2020" / "TL_UNIV_2020.shp"
SUBWAY_SHP = BASE_DIR.parent / "Datasets" / "B404. 수도권 지하철 공간데이터" / "2019" / "TB_O_SB_STATN_2019.shp"
OUTPUT_DIR = BASE_DIR / "visualizations" / "maps_optional"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("서울지도 기반 선택 시각화 3종")
print("="*80)
print()

# ===========================================================================
# 데이터 로드
# ===========================================================================
print("데이터 로딩...")

# 분석 결과 데이터 (327개 시장)
df_analysis = pd.read_csv(DATA_DIR / "step1_external_factors_analysis.csv", encoding='utf-8-sig')

# 전통시장 전체 데이터 (좌표 포함)
df_markets_full = pd.read_csv(MARKET_DATA, encoding='utf-8-sig')

# 조인
df_merged = df_analysis.merge(
    df_markets_full[['시장명', 'X', 'Y', '자치구']],
    on='시장명',
    how='left'
)

# 대학교 데이터
gdf_univ = gpd.read_file(UNIV_SHP, encoding='cp949')
# UTMK 좌표계로 변환 (EPSG:5179)
if gdf_univ.crs.to_epsg() != 5179:
    gdf_univ = gdf_univ.to_crs(epsg=5179)

# 지하철역 데이터
gdf_subway = gpd.read_file(SUBWAY_SHP, encoding='cp949')
if gdf_subway.crs.to_epsg() != 5179:
    gdf_subway = gdf_subway.to_crs(epsg=5179)

# 서울시만 필터링 (X, Y 범위로)
seoul_x_min, seoul_x_max = df_merged['X'].min() - 10000, df_merged['X'].max() + 10000
seoul_y_min, seoul_y_max = df_merged['Y'].min() - 10000, df_merged['Y'].max() + 10000

gdf_subway_seoul = gdf_subway.cx[seoul_x_min:seoul_x_max, seoul_y_min:seoul_y_max]

print(f"대학교 데이터: {len(gdf_univ)}개")
print(f"지하철역 데이터: {len(gdf_subway_seoul)}개 (서울 범위)")
print()

# ===========================================================================
# MAP 4. ③쇠퇴 시장 밀집 지역 (도시재생 우선순위)
# ===========================================================================
print("[MAP 4] ③쇠퇴 시장 밀집 지역...")

fig, ax = plt.subplots(figsize=(14, 12))

# 쇠퇴 시장만 필터링
df_decline = df_merged[df_merged['사분면'] == '③쇠퇴']

print(f"  쇠퇴 시장: {len(df_decline)}개")

# 배경: 전체 시장 회색으로
ax.scatter(df_merged['X'], df_merged['Y'],
          c='lightgray', s=30, alpha=0.3, edgecolors='none', label='기타 시장')

# 쇠퇴 시장 표시
ax.scatter(df_decline['X'], df_decline['Y'],
          c='#F44336', s=120, alpha=0.7, edgecolors='black', linewidth=1,
          label=f'③쇠퇴 시장 ({len(df_decline)}개)')

# 밀집도 분석을 위한 KDE (Kernel Density Estimation)
if len(df_decline) > 10:
    # 좌표가 있는 쇠퇴 시장만
    df_decline_coords = df_decline.dropna(subset=['X', 'Y'])

    if len(df_decline_coords) > 10:
        # KDE 계산
        xy = np.vstack([df_decline_coords['X'], df_decline_coords['Y']])
        kde = gaussian_kde(xy)

        # 그리드 생성
        x_grid = np.linspace(df_merged['X'].min(), df_merged['X'].max(), 100)
        y_grid = np.linspace(df_merged['Y'].min(), df_merged['Y'].max(), 100)
        X_grid, Y_grid = np.meshgrid(x_grid, y_grid)
        positions = np.vstack([X_grid.ravel(), Y_grid.ravel()])

        # 밀집도 계산
        Z = np.reshape(kde(positions).T, X_grid.shape)

        # 등고선으로 밀집도 표시
        contour = ax.contourf(X_grid, Y_grid, Z, levels=8, cmap='Reds', alpha=0.3)
        plt.colorbar(contour, ax=ax, label='밀집도 (높을수록 우선 재생 필요)')

# 우선순위 높은 시장 강조 (MZ매출 감소율 상위 10개)
df_priority = df_decline.nsmallest(10, 'MZ매출_증감률')
ax.scatter(df_priority['X'], df_priority['Y'],
          c='darkred', s=300, alpha=0.9, edgecolors='yellow', linewidth=3,
          marker='X', label='재생 최우선 (상위 10개)', zorder=10)

ax.set_xlabel('X 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_title('③쇠퇴 시장 밀집 지역 분석 (도시재생 우선순위)\n색상 농도 = 밀집도, X표시 = 최우선 재생 시장',
            fontsize=15, fontweight='bold', pad=20)
ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위
ax.set_xlim(df_merged['X'].min() - 5000, df_merged['X'].max() + 5000)
ax.set_ylim(df_merged['Y'].min() - 5000, df_merged['Y'].max() + 5000)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP4_쇠퇴시장_밀집지역.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP4_쇠퇴시장_밀집지역.png")
print()

# ===========================================================================
# MAP 5. ④잠재력 시장 분포 (청년창업 우선 지역)
# ===========================================================================
print("[MAP 5] ④잠재력 시장 분포...")

fig, ax = plt.subplots(figsize=(14, 12))

# 잠재력 시장만 필터링
df_potential = df_merged[df_merged['사분면'] == '④잠재력']

print(f"  잠재력 시장: {len(df_potential)}개")

# 배경: 전체 시장 회색으로
ax.scatter(df_merged['X'], df_merged['Y'],
          c='lightgray', s=30, alpha=0.3, edgecolors='none', label='기타 시장')

# 대학교 위치 표시
univ_x = [geom.x for geom in gdf_univ.geometry]
univ_y = [geom.y for geom in gdf_univ.geometry]
ax.scatter(univ_x, univ_y,
          c='purple', s=100, alpha=0.5, marker='^', edgecolors='black', linewidth=1,
          label=f'대학교 ({len(gdf_univ)}개)')

# 잠재력 시장 표시
ax.scatter(df_potential['X'], df_potential['Y'],
          c='#2196F3', s=200, alpha=0.8, edgecolors='black', linewidth=2,
          label=f'④잠재력 시장 ({len(df_potential)}개)', zorder=5)

# MZ매출 증가율 상위 10개 강조 (청년창업 최우선)
df_best_potential = df_potential.nlargest(10, 'MZ매출_증감률')
ax.scatter(df_best_potential['X'], df_best_potential['Y'],
          c='gold', s=400, alpha=0.9, edgecolors='black', linewidth=3,
          marker='*', label='청년창업 최우선 (상위 10개)', zorder=10)

ax.set_xlabel('X 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_title('④잠재력 시장 분포 및 대학교 위치\n별표 = 청년창업 최우선, 삼각형 = 대학교',
            fontsize=15, fontweight='bold', pad=20)
ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위
ax.set_xlim(df_merged['X'].min() - 5000, df_merged['X'].max() + 5000)
ax.set_ylim(df_merged['Y'].min() - 5000, df_merged['Y'].max() + 5000)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP5_잠재력시장_청년창업.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP5_잠재력시장_청년창업.png")
print()

# ===========================================================================
# MAP 6. 교통 접근성 vs 시장 성과
# ===========================================================================
print("[MAP 6] 교통 접근성 vs 시장 성과...")

fig, ax = plt.subplots(figsize=(14, 12))

# 지하철역 표시
subway_x = [geom.x for geom in gdf_subway_seoul.geometry]
subway_y = [geom.y for geom in gdf_subway_seoul.geometry]
ax.scatter(subway_x, subway_y,
          c='gray', s=20, alpha=0.4, marker='s', edgecolors='none',
          label=f'지하철역 ({len(gdf_subway_seoul)}개)')

# 사분면별 시장 표시
quad_colors = {
    '①활성화': '#4CAF50',
    '②과열/위험': '#FF9800',
    '③쇠퇴': '#F44336',
    '④잠재력': '#2196F3'
}

for quad, color in quad_colors.items():
    df_quad = df_merged[df_merged['사분면'] == quad]
    ax.scatter(df_quad['X'], df_quad['Y'],
              c=color, s=100, alpha=0.7, edgecolors='black', linewidth=0.5,
              label=f'{quad} ({len(df_quad)}개)')

# 지하철역과 가까운데 쇠퇴한 시장 강조 (교통≠성공 인사이트)
# 지하철역과의 거리 계산하여 가까운 시장 찾기
df_decline_with_coords = df_merged[df_merged['사분면'] == '③쇠퇴'].dropna(subset=['X', 'Y'])

# 각 쇠퇴 시장에서 가장 가까운 지하철역까지의 거리 계산
min_distances = []
for idx, market in df_decline_with_coords.iterrows():
    distances = []
    for geom in gdf_subway_seoul.geometry:
        dist = np.sqrt((market['X'] - geom.x)**2 + (market['Y'] - geom.y)**2)
        distances.append(dist)
    min_distances.append(min(distances) if distances else 10000)

df_decline_with_coords['min_subway_dist'] = min_distances

# 지하철역 500m 이내에 있는데 쇠퇴한 시장
df_decline_good_subway = df_decline_with_coords[df_decline_with_coords['min_subway_dist'] < 500]

if len(df_decline_good_subway) > 0:
    ax.scatter(df_decline_good_subway['X'], df_decline_good_subway['Y'],
              s=300, facecolors='none', edgecolors='yellow', linewidth=3,
              label=f'교통 좋아도 쇠퇴 ({len(df_decline_good_subway)}개)', zorder=10)

ax.set_xlabel('X 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_title('교통 접근성 vs 시장 성과\n노란 테두리 = 교통 좋아도 쇠퇴 (교통≠성공 증명)',
            fontsize=15, fontweight='bold', pad=20)
ax.legend(fontsize=10, loc='upper right', framealpha=0.9, ncol=2)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위
ax.set_xlim(df_merged['X'].min() - 5000, df_merged['X'].max() + 5000)
ax.set_ylim(df_merged['Y'].min() - 5000, df_merged['Y'].max() + 5000)

# 인사이트 텍스트 박스
insight_text = (
    "핵심 인사이트:\n"
    "교통 접근성이 좋아도 쇠퇴하는 시장 존재\n"
    "→ 전통 입지 이론의 한계 증명\n"
    "→ MZ세대는 '위치'가 아닌 '콘텐츠'로 선택"
)
ax.text(0.02, 0.02, insight_text,
       transform=ax.transAxes,
       fontsize=11, fontweight='bold',
       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, edgecolor='black', linewidth=2),
       verticalalignment='bottom')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP6_교통접근성_vs_성과.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP6_교통접근성_vs_성과.png")
print()

# ===========================================================================
# 완료
# ===========================================================================
print("="*80)
print("선택 3종 서울지도 시각화 완료!")
print("="*80)
print()
print(f"저장 위치: {OUTPUT_DIR}")
print()
print("생성된 파일:")
print("  - MAP4_쇠퇴시장_밀집지역.png")
print("  - MAP5_잠재력시장_청년창업.png")
print("  - MAP6_교통접근성_vs_성과.png")
