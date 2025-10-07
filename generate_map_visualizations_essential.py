"""
서울지도 기반 필수 시각화 3종
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Circle
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "results" / "external_factors"
MARKET_DATA = BASE_DIR.parent / "Datasets" / "전통시장 데이터" / "서울시 전통시장 현황 20250731_UTMK.csv"
OUTPUT_DIR = BASE_DIR / "visualizations" / "maps_essential"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("서울지도 기반 필수 시각화 3종")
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

# 상권코드로 조인하여 좌표 가져오기
# step1_external_factors_analysis.csv에 상권_코드가 있고, 전통시장 현황에는 시장명이 있음
# 시장명으로 매칭 시도
df_merged = df_analysis.merge(
    df_markets_full[['시장명', 'X', 'Y', '자치구']],
    on='시장명',
    how='left'
)

print(f"분석 대상 시장: {len(df_analysis)}개")
print(f"좌표 매칭 성공: {df_merged['X'].notna().sum()}개")
print()

# ===========================================================================
# MAP 1. 서울시 전통시장 4분면 분류 지도
# ===========================================================================
print("[MAP 1] 서울시 전통시장 4분면 분류 지도...")

fig, ax = plt.subplots(figsize=(14, 12))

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
              c=color, s=80, alpha=0.7, edgecolors='black', linewidth=0.5,
              label=f'{quad} ({len(df_quad)}개)')

ax.set_xlabel('X 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_title('서울시 전통시장 4분면 분류 지도 (327개 시장)\n색상 = 활성화 단계',
            fontsize=15, fontweight='bold', pad=20)
ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위 조정 (서울시 범위)
ax.set_xlim(df_merged['X'].min() - 5000, df_merged['X'].max() + 5000)
ax.set_ylim(df_merged['Y'].min() - 5000, df_merged['Y'].max() + 5000)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP1_4분면_분류_지도.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP1_4분면_분류_지도.png")
print()

# ===========================================================================
# MAP 2. 자치구별 MZ매출 증감률 히트맵
# ===========================================================================
print("[MAP 2] 자치구별 MZ매출 증감률 히트맵...")

# 자치구별 평균 MZ매출 증감률 계산
df_gu = df_merged.groupby('자치구').agg({
    'MZ매출_증감률': 'mean',
    'X': 'mean',
    'Y': 'mean',
    '시장명': 'count'
}).reset_index()
df_gu.rename(columns={'시장명': '시장수'}, inplace=True)

fig, ax = plt.subplots(figsize=(14, 12))

# 색상 맵 (빨강: 감소, 초록: 증가)
scatter = ax.scatter(df_gu['X'], df_gu['Y'],
                    c=df_gu['MZ매출_증감률'],
                    s=df_gu['시장수']*50,  # 시장 수에 비례하는 크기
                    cmap='RdYlGn', vmin=-50, vmax=50,
                    alpha=0.7, edgecolors='black', linewidth=2)

# 자치구 이름 표시
for idx, row in df_gu.iterrows():
    ax.annotate(row['자치구'],
               (row['X'], row['Y']),
               fontsize=9, fontweight='bold',
               ha='center', va='bottom',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

# 컬러바
cbar = plt.colorbar(scatter, ax=ax, label='MZ매출 증감률 (%)')
cbar.set_label('MZ매출 증감률 (%)', fontsize=12, fontweight='bold')

ax.set_xlabel('X 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_title('자치구별 MZ매출 증감률 히트맵\n(크기 = 시장 수, 색상 = 평균 증감률)',
            fontsize=15, fontweight='bold', pad=20)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위 조정
ax.set_xlim(df_merged['X'].min() - 5000, df_merged['X'].max() + 5000)
ax.set_ylim(df_merged['Y'].min() - 5000, df_merged['Y'].max() + 5000)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP2_자치구별_MZ매출증감률.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP2_자치구별_MZ매출증감률.png")
print()

# ===========================================================================
# MAP 3. 대표 사례 4개 시장 위치
# ===========================================================================
print("[MAP 3] 대표 사례 4개 시장 위치...")

fig, ax = plt.subplots(figsize=(14, 12))

# 전체 시장 배경으로 표시
ax.scatter(df_merged['X'], df_merged['Y'],
          c='lightgray', s=30, alpha=0.3, edgecolors='none')

# 대표 사례 4개
representative_markets = {
    '봉천중앙시장': ('①활성화', '#4CAF50'),
    '까치산시장': ('②과열/위험', '#FF9800'),
    '남이동길골목형상점가': ('③쇠퇴', '#F44336'),  # 실제 이름 확인 필요
    '중곡제일시장': ('④잠재력', '#2196F3')
}

# 대표 사례 찾기
for market_name, (quad, color) in representative_markets.items():
    df_rep = df_merged[df_merged['시장명'].str.contains(market_name, na=False)]

    if len(df_rep) == 0:
        # 이름이 정확히 일치하지 않으면 부분 검색
        search_keyword = market_name.replace('시장', '').replace('상점가', '')[:4]
        df_rep = df_merged[df_merged['시장명'].str.contains(search_keyword, na=False)]

    if len(df_rep) > 0:
        for idx, row in df_rep.iterrows():
            # 시장 위치 표시
            ax.scatter(row['X'], row['Y'],
                      c=color, s=500, alpha=0.8, edgecolors='black', linewidth=3,
                      marker='*', zorder=10)

            # 500m 버퍼 표시
            circle = Circle((row['X'], row['Y']), 500,
                          color=color, alpha=0.1, linewidth=2,
                          linestyle='--', fill=True, zorder=5)
            ax.add_patch(circle)

            # 시장 이름과 정보 표시
            info_text = f"{row['시장명']}\n{quad}\n점포: {row['점포_증감률']:.1f}%\nMZ: {row['MZ매출_증감률']:.1f}%"
            ax.annotate(info_text,
                       (row['X'], row['Y']),
                       xytext=(20, 20), textcoords='offset points',
                       fontsize=10, fontweight='bold',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor=color, alpha=0.8, edgecolor='black'),
                       arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', lw=2))

ax.set_xlabel('X 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_ylabel('Y 좌표 (UTMK)', fontsize=12, fontweight='bold')
ax.set_title('대표 사례 4개 시장 위치 및 500m 영향권\n(별 = 대표 시장, 점선 원 = 500m 버퍼)',
            fontsize=15, fontweight='bold', pad=20)
ax.grid(True, alpha=0.2, linestyle='--')

# 축 범위 조정
ax.set_xlim(df_merged['X'].min() - 5000, df_merged['X'].max() + 5000)
ax.set_ylim(df_merged['Y'].min() - 5000, df_merged['Y'].max() + 5000)

# 범례
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#4CAF50', edgecolor='black', label='①활성화: 봉천중앙시장'),
    Patch(facecolor='#FF9800', edgecolor='black', label='②과열/위험: 까치산시장'),
    Patch(facecolor='#F44336', edgecolor='black', label='③쇠퇴: 남영골목상점가'),
    Patch(facecolor='#2196F3', edgecolor='black', label='④잠재력: 중곡제일시장')
]
ax.legend(handles=legend_elements, fontsize=11, loc='upper right', framealpha=0.9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'MAP3_대표사례_4개시장.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: MAP3_대표사례_4개시장.png")
print()

# ===========================================================================
# 완료
# ===========================================================================
print("="*80)
print("필수 3종 서울지도 시각화 완료!")
print("="*80)
print()
print(f"저장 위치: {OUTPUT_DIR}")
print()
print("생성된 파일:")
print("  - MAP1_4분면_분류_지도.png")
print("  - MAP2_자치구별_MZ매출증감률.png")
print("  - MAP3_대표사례_4개시장.png")
