# -*- coding: utf-8 -*-
"""
시각화 수정: 포지셔닝맵 극단값 처리 + 예산배분 금액 제거
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# Setup paths
BASE_DIR = Path(r"C:\Users\asus\DMU\BigData_Campus")
IDEAV2_DIR = BASE_DIR / "ideav2"
DATA_DIR = IDEAV2_DIR / "results" / "external_factors"
OUTPUT_DIR = IDEAV2_DIR / "visualizations"

print("=" * 80)
print("시각화 수정")
print("=" * 80)
print()

# 데이터 로드
df = pd.read_csv(DATA_DIR / "step1_external_factors_analysis.csv", encoding='utf-8-sig')
print(f"총 {len(df)}개 시장 데이터 로드")

# 색상 정의
colors = {
    '①활성화': '#4CAF50',
    '②과열/위험': '#FF9800',
    '③쇠퇴': '#F44336',
    '④잠재력': '#2196F3'
}

# ===========================================================================
# 1. 포지셔닝맵 수정 (극단값 제거)
# ===========================================================================
print("\n[1] 포지셔닝맵 수정 (극단값 처리)...")

# 극단값 제거: 상위/하위 1% 제거
mz_percentiles = df['MZ매출_증감률'].quantile([0.01, 0.99])
store_percentiles = df['점포_증감률'].quantile([0.01, 0.99])

df_filtered = df[
    (df['MZ매출_증감률'] >= mz_percentiles[0.01]) &
    (df['MZ매출_증감률'] <= mz_percentiles[0.99]) &
    (df['점포_증감률'] >= store_percentiles[0.01]) &
    (df['점포_증감률'] <= store_percentiles[0.99])
]

print(f"  극단값 제거 전: {len(df)}개")
print(f"  극단값 제거 후: {len(df_filtered)}개")
print(f"  MZ매출 증감률 범위: {df_filtered['MZ매출_증감률'].min():.1f}% ~ {df_filtered['MZ매출_증감률'].max():.1f}%")
print(f"  점포 증감률 범위: {df_filtered['점포_증감률'].min():.1f}% ~ {df_filtered['점포_증감률'].max():.1f}%")

fig, ax = plt.subplots(figsize=(12, 10))

for quadrant in df_filtered['사분면'].unique():
    if pd.notna(quadrant):
        subset = df_filtered[df_filtered['사분면'] == quadrant]
        ax.scatter(subset['점포_증감률'], subset['MZ매출_증감률'],
                  c=colors.get(quadrant, 'gray'), label=quadrant,
                  alpha=0.6, s=100, edgecolors='white', linewidth=0.8)

# 축 설정
ax.axhline(y=0, color='black', linestyle='-', linewidth=2)
ax.axvline(x=0, color='black', linestyle='-', linewidth=2)

ax.set_xlabel('점포 증감률 (%)', fontsize=14, fontweight='bold')
ax.set_ylabel('MZ매출 증감률 (%)', fontsize=14, fontweight='bold')
ax.set_title('전통시장 4분면 분류 (점포 vs MZ매출)\n극단값 제외', fontsize=16, fontweight='bold', pad=20)

# 축 범위 설정
ax.set_xlim(-15, 15)
ax.set_ylim(-60, 100)

# 범례
ax.legend(loc='upper left', fontsize=12, frameon=True, shadow=True)

# 사분면 레이블
ax.text(0.02, 0.98, '④잠재력\n(52개, 15.9%)', transform=ax.transAxes,
        fontsize=12, va='top', ha='left', color=colors['④잠재력'],
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=colors['④잠재력'], linewidth=2))
ax.text(0.98, 0.98, '①활성화\n(64개, 19.6%)', transform=ax.transAxes,
        fontsize=12, va='top', ha='right', color=colors['①활성화'],
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=colors['①활성화'], linewidth=2))
ax.text(0.02, 0.02, '③쇠퇴\n(115개, 35.2%)', transform=ax.transAxes,
        fontsize=12, va='bottom', ha='left', color=colors['③쇠퇴'],
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=colors['③쇠퇴'], linewidth=2))
ax.text(0.98, 0.02, '②과열/위험\n(96개, 29.4%)', transform=ax.transAxes,
        fontsize=12, va='bottom', ha='right', color=colors['②과열/위험'],
        fontweight='bold',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=colors['②과열/위험'], linewidth=2))

ax.grid(True, alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P07_4분면_포지셔닝맵.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P07_4분면_포지셔닝맵.png")

# ===========================================================================
# 2. 예산 배분 원형 차트 수정 (금액 제거)
# ===========================================================================
print("\n[2] 예산 배분 원형 차트 수정 (금액 제거)...")

budget_labels = ['③쇠퇴', '④잠재력', '②과열/위험', '①활성화']
budget_pcts = [67, 25, 5, 3]
colors_budget = [colors['③쇠퇴'], colors['④잠재력'], colors['②과열/위험'], colors['①활성화']]

fig, ax = plt.subplots(figsize=(10, 8))

def make_autopct(pct):
    return f'{pct:.0f}%'

wedges, texts, autotexts = ax.pie(budget_pcts, labels=budget_labels,
                                    autopct=make_autopct,
                                    colors=colors_budget, startangle=90,
                                    textprops={'fontsize': 12, 'fontweight': 'bold'},
                                    explode=(0.05, 0.05, 0.05, 0.05))

# 퍼센트 텍스트 스타일
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(14)
    autotext.set_fontweight('bold')

# 레이블 텍스트 스타일
for text in texts:
    text.set_fontsize(13)
    text.set_fontweight('bold')

ax.set_title('유형별 예산 배분 비율', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P13_예산배분.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P13_예산배분.png")

print("\n" + "=" * 80)
print("수정 완료!")
print("=" * 80)
print(f"\n출력 폴더: {OUTPUT_DIR}")
print("\n수정된 파일:")
print("  - P07_4분면_포지셔닝맵.png (극단값 제거)")
print("  - P13_예산배분.png (금액 제거)")
