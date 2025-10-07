# -*- coding: utf-8 -*-
"""
PPT 시각화 생성 스크립트
PPT_최종_콘텐츠_v3.md 기반
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
import seaborn as sns

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# Setup paths
BASE_DIR = Path(r"C:\Users\asus\DMU\BigData_Campus")
IDEAV2_DIR = BASE_DIR / "ideav2"
DATA_DIR = IDEAV2_DIR / "results" / "external_factors"
OUTPUT_DIR = IDEAV2_DIR / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("PPT 시각화 생성")
print("=" * 80)
print()

# ===========================================================================
# 데이터 로드
# ===========================================================================
print("[1] 데이터 로드...")
df = pd.read_csv(DATA_DIR / "step1_external_factors_analysis.csv", encoding='utf-8-sig')
print(f"  총 {len(df)}개 시장 데이터 로드 완료")
print()

# 색상 정의
colors = {
    '①활성화': '#4CAF50',
    '②과열/위험': '#FF9800',
    '③쇠퇴': '#F44336',
    '④잠재력': '#2196F3'
}

# ===========================================================================
# P2. 상위/하위 20% 비교 (양극화)
# ===========================================================================
print("[2] P2. 양극화 분석 그래프 생성...")

# 상위/하위 20% 계산
top_20_pct = df.nlargest(int(len(df) * 0.2), 'MZ매출_증감률')
bottom_20_pct = df.nsmallest(int(len(df) * 0.2), 'MZ매출_증감률')

top_avg = top_20_pct['MZ매출_증감률'].mean()
bottom_avg = bottom_20_pct['MZ매출_증감률'].mean()
gap = top_avg - bottom_avg

fig, ax = plt.subplots(figsize=(10, 6))
categories = ['상위 20%', '하위 20%']
values = [top_avg, bottom_avg]
colors_bar = ['#4CAF50', '#F44336']

bars = ax.bar(categories, values, color=colors_bar, alpha=0.8, width=0.6)

# 값 표시
for bar, val in zip(bars, values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:+.1f}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax.set_ylabel('MZ매출 증감률 (%)', fontsize=12)
ax.set_title('전통시장 MZ매출 증감률 - 상위/하위 20% 비교\n격차: {:.1f}%p'.format(gap),
             fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P02_양극화_비교.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P02_양극화_비교.png")
print()

# ===========================================================================
# P7-1. 4분면 포지셔닝 맵
# ===========================================================================
print("[3] P7-1. 4분면 포지셔닝 맵 생성...")

fig, ax = plt.subplots(figsize=(12, 10))

for quadrant in df['사분면'].unique():
    if pd.notna(quadrant):
        subset = df[df['사분면'] == quadrant]
        ax.scatter(subset['점포_증감률'], subset['MZ매출_증감률'],
                  c=colors.get(quadrant, 'gray'), label=quadrant,
                  alpha=0.6, s=80, edgecolors='white', linewidth=0.5)

# 축 설정
ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5)
ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)

ax.set_xlabel('점포 증감률 (%)', fontsize=13, fontweight='bold')
ax.set_ylabel('MZ매출 증감률 (%)', fontsize=13, fontweight='bold')
ax.set_title('전통시장 4분면 분류 (점포 vs MZ매출)', fontsize=15, fontweight='bold', pad=20)

# 범례
ax.legend(loc='upper left', fontsize=11, frameon=True, shadow=True)

# 사분면 레이블
ax.text(0.02, 0.98, '④잠재력\n(52개, 15.9%)', transform=ax.transAxes,
        fontsize=11, va='top', ha='left', color=colors['④잠재력'],
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.text(0.98, 0.98, '①활성화\n(64개, 19.6%)', transform=ax.transAxes,
        fontsize=11, va='top', ha='right', color=colors['①활성화'],
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.text(0.02, 0.02, '③쇠퇴\n(115개, 35.2%)', transform=ax.transAxes,
        fontsize=11, va='bottom', ha='left', color=colors['③쇠퇴'],
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
ax.text(0.98, 0.02, '②과열/위험\n(96개, 29.4%)', transform=ax.transAxes,
        fontsize=11, va='bottom', ha='right', color=colors['②과열/위험'],
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P07_4분면_포지셔닝맵.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P07_4분면_포지셔닝맵.png")
print()

# ===========================================================================
# P7-2. 유형별 비율 원형 차트
# ===========================================================================
print("[4] P7-2. 유형별 비율 원형 차트 생성...")

quadrant_counts = df['사분면'].value_counts()
quadrant_order = ['①활성화', '②과열/위험', '③쇠퇴', '④잠재력']
counts = [quadrant_counts.get(q, 0) for q in quadrant_order]
colors_pie = [colors[q] for q in quadrant_order]

fig, ax = plt.subplots(figsize=(10, 8))
wedges, texts, autotexts = ax.pie(counts, labels=quadrant_order, autopct='%1.1f%%',
                                    colors=colors_pie, startangle=90,
                                    textprops={'fontsize': 12, 'fontweight': 'bold'},
                                    explode=(0.05, 0.05, 0.05, 0.05))

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(11)

ax.set_title('전통시장 유형별 분포 (총 327개)', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P07_유형별_비율.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P07_유형별_비율.png")
print()

# ===========================================================================
# P7-3. 유형별 평균 증감률 막대그래프
# ===========================================================================
print("[5] P7-3. 유형별 평균 증감률 막대그래프 생성...")

quadrant_stats = df.groupby('사분면').agg({
    '점포_증감률': 'mean',
    'MZ매출_증감률': 'mean'
}).reindex(quadrant_order)

fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(quadrant_order))
width = 0.35

bars1 = ax.bar(x - width/2, quadrant_stats['점포_증감률'], width,
               label='점포 증감률', color='#607D8B', alpha=0.8)
bars2 = ax.bar(x + width/2, quadrant_stats['MZ매출_증감률'], width,
               label='MZ매출 증감률', color='#FF5722', alpha=0.8)

# 값 표시
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:+.1f}%', ha='center', va='bottom' if height > 0 else 'top',
                fontsize=10, fontweight='bold')

ax.set_ylabel('증감률 (%)', fontsize=12)
ax.set_title('유형별 평균 증감률 비교', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(quadrant_order, fontsize=11)
ax.legend(fontsize=11)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P07_유형별_평균증감률.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P07_유형별_평균증감률.png")
print()

# ===========================================================================
# P10-1. MZ세대 SNS 이용률 막대그래프
# ===========================================================================
print("[6] P10-1. MZ세대 SNS 이용률 막대그래프 생성...")

fig, ax = plt.subplots(figsize=(8, 6))
age_groups = ['20대', '30대']
usage_rates = [95.3, 92.1]
colors_bar = ['#2196F3', '#4CAF50']

bars = ax.bar(age_groups, usage_rates, color=colors_bar, alpha=0.8, width=0.5)

for bar, val in zip(bars, usage_rates):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

ax.set_ylabel('SNS 이용률 (%)', fontsize=12)
ax.set_ylim(0, 110)
ax.set_title('MZ세대 SNS 이용률\n(출처: 한국언론진흥재단, 2024)',
             fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P10_SNS이용률.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P10_SNS이용률.png")
print()

# ===========================================================================
# P10-2. 맛집 선택 시 정보원 순위
# ===========================================================================
print("[7] P10-2. 맛집 선택 시 정보원 순위 그래프 생성...")

fig, ax = plt.subplots(figsize=(10, 6))
sources = ['인스타그램', '유튜브', '지인 추천', '교통 접근성']
percentages = [68, 52, 47, 23]
colors_bar = ['#E91E63', '#F44336', '#FF9800', '#9E9E9E']

bars = ax.barh(sources, percentages, color=colors_bar, alpha=0.8)

for bar, val in zip(bars, percentages):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2.,
            f'{val}%', ha='left', va='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8, pad=0.3))

ax.set_xlabel('응답 비율 (%)', fontsize=12)
ax.set_title('MZ세대 맛집 선택 시 정보원\n(출처: 대한상공회의소, 2023)',
             fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P10_맛집선택_정보원.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P10_맛집선택_정보원.png")
print()

# ===========================================================================
# P11. 전통 입지 요인 상관관계
# ===========================================================================
print("[8] P11. 전통 입지 요인 상관관계 그래프 생성...")

factors = ['버스접근성점수', '총_업종_500m', '500m내_정류장수']
correlations = []

for factor in factors:
    valid_data = df[[factor, 'MZ매출_증감률']].dropna()
    if len(valid_data) > 0:
        corr = valid_data[factor].corr(valid_data['MZ매출_증감률'])
        correlations.append(corr)

factor_labels = ['버스 접근성', '카페/음식점 수', '정류장 수']

fig, ax = plt.subplots(figsize=(10, 6))
colors_bar = ['#F44336' if c < 0 else '#4CAF50' for c in correlations]
bars = ax.bar(factor_labels, correlations, color=colors_bar, alpha=0.8, width=0.6)

for bar, val in zip(bars, correlations):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:+.3f}', ha='center', va='bottom' if height > 0 else 'top',
            fontsize=12, fontweight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.set_ylabel('상관계수', fontsize=12)
ax.set_title('전통 입지 요인과 MZ매출 증감률의 상관관계\n(모두 음의 상관 → 전통 이론 무용)',
             fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(-0.15, 0.15)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P11_상관관계_분석.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P11_상관관계_분석.png")
print()

# ===========================================================================
# P13. 예산 배분 원형 차트 (퍼센트 강조)
# ===========================================================================
print("[9] P13. 예산 배분 원형 차트 생성...")

budget_labels = ['③쇠퇴\n250억원', '④잠재력\n100억원', '②과열/위험\n20억원', '①활성화\n10억원']
budget_values = [250, 100, 20, 10]
budget_pcts = [66, 26, 5, 3]
colors_budget = [colors['③쇠퇴'], colors['④잠재력'], colors['②과열/위험'], colors['①활성화']]

fig, ax = plt.subplots(figsize=(10, 8))

def make_autopct(values):
    def my_autopct(pct):
        return f'{pct:.0f}%'
    return my_autopct

wedges, texts, autotexts = ax.pie(budget_values, labels=budget_labels,
                                    autopct=make_autopct(budget_values),
                                    colors=colors_budget, startangle=90,
                                    textprops={'fontsize': 11, 'fontweight': 'bold'},
                                    explode=(0.05, 0.05, 0.05, 0.05))

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(12)
    autotext.set_fontweight('bold')

ax.set_title('유형별 예산 배분 (총 380억원)', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P13_예산배분.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P13_예산배분.png")
print()

# ===========================================================================
# 대표 사례 비교 그래프
# ===========================================================================
print("[10] 대표 사례 비교 그래프 생성...")

# 대표 사례 데이터
representative = {
    '시장명': ['봉천중앙시장\n(①활성화)', '까치산시장\n(②과열/위험)',
               '말죽거리상점가\n(③쇠퇴)', '중곡제일시장\n(④잠재력)'],
    '점포': [4.29, 1.62, -1.65, -2.09],
    'MZ매출': [13.44, -15.62, -18.69, 23.02]
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 점포 증감률
colors_case = [colors['①활성화'], colors['②과열/위험'], colors['③쇠퇴'], colors['④잠재력']]
bars1 = ax1.bar(range(4), representative['점포'], color=colors_case, alpha=0.8, width=0.6)
ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax1.set_ylabel('점포 증감률 (%)', fontsize=11)
ax1.set_title('유형별 대표 사례 - 점포 증감률', fontsize=13, fontweight='bold')
ax1.set_xticks(range(4))
ax1.set_xticklabels(representative['시장명'], fontsize=9)
ax1.grid(axis='y', alpha=0.3)

for bar, val in zip(bars1, representative['점포']):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:+.1f}%', ha='center', va='bottom' if height > 0 else 'top',
            fontsize=10, fontweight='bold')

# MZ매출 증감률
bars2 = ax2.bar(range(4), representative['MZ매출'], color=colors_case, alpha=0.8, width=0.6)
ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax2.set_ylabel('MZ매출 증감률 (%)', fontsize=11)
ax2.set_title('유형별 대표 사례 - MZ매출 증감률', fontsize=13, fontweight='bold')
ax2.set_xticks(range(4))
ax2.set_xticklabels(representative['시장명'], fontsize=9)
ax2.grid(axis='y', alpha=0.3)

for bar, val in zip(bars2, representative['MZ매출']):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:+.1f}%', ha='center', va='bottom' if height > 0 else 'top',
            fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P08_P09_대표사례_비교.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P08_P09_대표사례_비교.png")
print()

print("=" * 80)
print("시각화 생성 완료!")
print("=" * 80)
print(f"\n출력 폴더: {OUTPUT_DIR}")
print("\n생성된 파일:")
for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"  - {file.name}")
