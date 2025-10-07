# -*- coding: utf-8 -*-
"""
추가 시각화 생성 - 1순위 (필수 10개)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# Setup paths
BASE_DIR = Path(r"C:\Users\asus\DMU\BigData_Campus")
IDEAV2_DIR = BASE_DIR / "ideav2"
DATA_DIR = IDEAV2_DIR / "results" / "external_factors"
OUTPUT_DIR = IDEAV2_DIR / "visualizations" / "additional_priority1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("추가 시각화 생성 - 1순위 (필수 10개)")
print("=" * 80)
print()

# ===========================================================================
# A1. 지하철 vs 버스 접근성 산점도
# ===========================================================================
print("[A1] 지하철 vs 버스 접근성 산점도...")

df_transport = pd.read_csv(DATA_DIR / "preprocessed_2022_2024_data.csv", encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(10, 8))

# 총 야간 교통량 계산
df_transport['total_night'] = df_transport['지하철_야간승하차_500m'] + df_transport['버스_야간승하차_500m']

scatter = ax.scatter(df_transport['지하철역_500m'],
                     df_transport['버스정류장_500m'],
                     s=df_transport['total_night']/5000,  # 크기 조정
                     alpha=0.6,
                     c=df_transport['total_night'],
                     cmap='YlOrRd',
                     edgecolors='white',
                     linewidth=0.5)

# 회귀선
from scipy import stats
mask = ~(np.isnan(df_transport['지하철역_500m']) | np.isnan(df_transport['버스정류장_500m']))
slope, intercept, r_value, p_value, std_err = stats.linregress(
    df_transport.loc[mask, '지하철역_500m'],
    df_transport.loc[mask, '버스정류장_500m']
)
line_x = np.array([df_transport['지하철역_500m'].min(), df_transport['지하철역_500m'].max()])
line_y = slope * line_x + intercept
ax.plot(line_x, line_y, 'r--', linewidth=2, alpha=0.8,
        label=f'회귀선 (R²={r_value**2:.3f})')

ax.set_xlabel('지하철역 수 (500m 내)', fontsize=12, fontweight='bold')
ax.set_ylabel('버스정류장 수 (500m 내)', fontsize=12, fontweight='bold')
ax.set_title('전통시장 교통 접근성 분석\n지하철 vs 버스 (점 크기: 야간 교통량)',
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper left', fontsize=10)
ax.grid(True, alpha=0.3)

# 컬러바
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('총 야간 교통량', fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'A1_지하철_버스_접근성_산점도.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: A1_지하철_버스_접근성_산점도.png")
print()

# ===========================================================================
# A2. 야간 교통 이용 버블차트
# ===========================================================================
print("[A2] 야간 교통 이용 버블차트...")

fig, ax = plt.subplots(figsize=(12, 8))

# 상위 30개 시장만 표시 (가독성)
df_top30 = df_transport.nlargest(30, 'total_night')

scatter = ax.scatter(df_top30['지하철_야간승하차_500m'],
                     df_top30['버스_야간승하차_500m'],
                     s=df_top30['total_night']/3000,
                     alpha=0.6,
                     c=df_top30['total_night'],
                     cmap='plasma',
                     edgecolors='white',
                     linewidth=1)

ax.set_xlabel('지하철 야간승하차 (20-23시)', fontsize=12, fontweight='bold')
ax.set_ylabel('버스 야간승하차 (20-23시)', fontsize=12, fontweight='bold')
ax.set_title('전통시장 야간 교통 이용 패턴 (상위 30개 시장)',
             fontsize=14, fontweight='bold', pad=20)
ax.grid(True, alpha=0.3)

# 컬러바
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('총 야간 교통량', fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'A2_야간_교통_이용_버블차트.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: A2_야간_교통_이용_버블차트.png")
print()

# ===========================================================================
# B1. 상관계수 히트맵
# ===========================================================================
print("[B1] 상관계수 히트맵...")

df_corr = pd.read_csv(DATA_DIR / "step1_correlations.csv", encoding='utf-8-sig')

# 데이터 준비
factors = df_corr['Unnamed: 0'].tolist()
correlations = df_corr['상관계수'].values.reshape(1, -1)
p_values = df_corr['p-value'].values

fig, ax = plt.subplots(figsize=(14, 3))

# 히트맵
im = ax.imshow(correlations, cmap='RdYlGn', aspect='auto', vmin=-0.15, vmax=0.15)

# 축 설정
ax.set_xticks(np.arange(len(factors)))
ax.set_xticklabels(factors, rotation=45, ha='right', fontsize=10)
ax.set_yticks([0])
ax.set_yticklabels(['MZ매출\n증감률'], fontsize=11, fontweight='bold')

# 값 주석
for i in range(len(factors)):
    text = f'{correlations[0, i]:.3f}'
    if p_values[i] < 0.1:
        text += '*'
    ax.text(i, 0, text, ha='center', va='center', fontsize=10, fontweight='bold')

ax.set_title('외부 요인과 MZ매출 증감률의 상관관계\n(*: p<0.1, 모두 음의 상관)',
             fontsize=13, fontweight='bold', pad=15)

# 컬러바
cbar = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.15)
cbar.set_label('상관계수', fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'B1_상관계수_히트맵.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: B1_상관계수_히트맵.png")
print()

# ===========================================================================
# B2. 상관계수 순위 막대그래프
# ===========================================================================
print("[B2] 상관계수 순위 막대그래프...")

# 상관계수 크기 순으로 정렬
df_corr_sorted = df_corr.sort_values('상관계수')

fig, ax = plt.subplots(figsize=(10, 8))

# 색상 설정 (유의성별)
colors = []
for p in df_corr_sorted['p-value']:
    if p < 0.05:
        colors.append('#F44336')  # 빨강
    elif p < 0.1:
        colors.append('#FF9800')  # 주황
    else:
        colors.append('#9E9E9E')  # 회색

bars = ax.barh(df_corr_sorted['Unnamed: 0'], df_corr_sorted['상관계수'],
               color=colors, alpha=0.8)

ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
ax.set_xlabel('상관계수', fontsize=12, fontweight='bold')
ax.set_title('외부 요인 상관계수 순위\n(빨강: p<0.05, 주황: p<0.1, 회색: p≥0.1)',
             fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)

# 값 표시
for bar, val in zip(bars, df_corr_sorted['상관계수']):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
            ha='left' if width < 0 else 'right', va='center',
            fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'B2_상관계수_순위_막대그래프.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: B2_상관계수_순위_막대그래프.png")
print()

# ===========================================================================
# C1. 사분면별 레이더 차트
# ===========================================================================
print("[C1] 사분면별 레이더 차트...")

df_quad = pd.read_csv(DATA_DIR / "step1_quadrant_comparison.csv", encoding='utf-8-sig')

# 7개 요인 선택 (평균값)
factors_radar = [
    '500m내_정류장수_mean',
    '총_하차인원_mean',
    '버스접근성점수_mean',
    '카페_500m_mean',
    '음식점_500m_mean',
    '총_업종_500m_mean',
    '업종다양성점수_mean'
]

factor_labels = [
    '정류장수',
    '하차인원',
    '버스접근성',
    '카페',
    '음식점',
    '총업종',
    '업종다양성'
]

# 정규화 (0-1)
df_radar = df_quad[['사분면'] + factors_radar].copy()
for col in factors_radar:
    min_val = df_radar[col].min()
    max_val = df_radar[col].max()
    df_radar[col] = (df_radar[col] - min_val) / (max_val - min_val)

# 레이더 차트
angles = np.linspace(0, 2 * np.pi, len(factor_labels), endpoint=False).tolist()
angles += angles[:1]  # 닫기

colors = {
    '①활성화': '#4CAF50',
    '②과열/위험': '#FF9800',
    '③쇠퇴': '#F44336',
    '④잠재력': '#2196F3'
}

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

for idx, row in df_radar.iterrows():
    values = row[factors_radar].tolist()
    values += values[:1]  # 닫기

    quad = row['사분면']
    ax.plot(angles, values, 'o-', linewidth=2, label=quad, color=colors[quad])
    ax.fill(angles, values, alpha=0.15, color=colors[quad])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(factor_labels, fontsize=11)
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
ax.grid(True, alpha=0.3)
ax.set_title('사분면별 외부 요인 프로필 (정규화)',
             fontsize=14, fontweight='bold', pad=30)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'C1_사분면별_레이더차트.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: C1_사분면별_레이더차트.png")
print()

# ===========================================================================
# C3. 사분면 특성 히트맵
# ===========================================================================
print("[C3] 사분면 특성 히트맵...")

# 데이터 준비
df_heatmap = df_quad.set_index('사분면')[factors_radar]

# 정규화
df_heatmap_norm = df_heatmap.copy()
for col in df_heatmap.columns:
    min_val = df_heatmap[col].min()
    max_val = df_heatmap[col].max()
    df_heatmap_norm[col] = (df_heatmap[col] - min_val) / (max_val - min_val)

# 컬럼명 변경
df_heatmap_norm.columns = factor_labels

fig, ax = plt.subplots(figsize=(12, 6))

im = sns.heatmap(df_heatmap_norm, annot=True, fmt='.2f', cmap='YlOrRd',
                 cbar_kws={'label': '정규화 값 (0-1)'},
                 linewidths=1, linecolor='white',
                 ax=ax)

ax.set_title('사분면별 외부 요인 히트맵 (정규화)', fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel('')
ax.set_ylabel('사분면', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'C3_사분면_특성_히트맵.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: C3_사분면_특성_히트맵.png")
print()

# ===========================================================================
# D1. 모델 성능 비교 막대그래프
# ===========================================================================
print("[D1] 모델 성능 비교 막대그래프...")

df_models = pd.read_csv(DATA_DIR / "step3_model_comparison.csv", encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(df_models))
width = 0.35

bars1 = ax.bar(x - width/2, df_models['R²_훈련'], width,
               label='훈련 R²', color='#2196F3', alpha=0.8)
bars2 = ax.bar(x + width/2, df_models['R²_테스트'], width,
               label='테스트 R²', color='#F44336', alpha=0.8)

ax.set_xlabel('모델', fontsize=12, fontweight='bold')
ax.set_ylabel('R² 점수', fontsize=12, fontweight='bold')
ax.set_title('회귀분석 모델 성능 비교\n(GradientBoosting 과적합 주의)',
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(df_models['모델'], fontsize=11)
ax.legend(fontsize=11)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(axis='y', alpha=0.3)

# 값 표시
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if abs(height) < 10:  # 정상 범위
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center',
                    va='bottom' if height > 0 else 'top',
                    fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'D1_모델_성능_비교.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: D1_모델_성능_비교.png")
print()

# ===========================================================================
# D2. 특성 중요도 순위 (RandomForest)
# ===========================================================================
print("[D2] 특성 중요도 순위 (RandomForest)...")

df_importance = pd.read_csv(DATA_DIR / "step3_rf_feature_importance.csv", encoding='utf-8-sig')
df_importance = df_importance.sort_values('중요도')

fig, ax = plt.subplots(figsize=(10, 8))

colors_imp = ['#4CAF50' if i >= len(df_importance)-3 else '#2196F3'
              for i in range(len(df_importance))]

bars = ax.barh(df_importance['변수'], df_importance['중요도'],
               color=colors_imp, alpha=0.8)

ax.set_xlabel('특성 중요도', fontsize=12, fontweight='bold')
ax.set_title('RandomForest 특성 중요도 (MZ매출 증감률 예측)',
             fontsize=14, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)

# 값 표시
for bar, val in zip(bars, df_importance['중요도']):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{val:.3f}',
            ha='left', va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'D2_특성중요도_RandomForest.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: D2_특성중요도_RandomForest.png")
print()

# ===========================================================================
# E1. 날씨별 영향도 막대그래프
# ===========================================================================
print("[E1] 날씨별 영향도 막대그래프...")

df_weather = pd.read_csv(DATA_DIR / "weather_impact_analysis.csv", encoding='utf-8-sig')

fig, ax = plt.subplots(figsize=(12, 8))

x = np.arange(len(df_weather))
width = 0.35

# 퍼센트 값 추출 (문자열에서 숫자만)
outside_vals = []
traditional_vals = []

for idx, row in df_weather.iterrows():
    outside_str = str(row['실외시장_영향'])
    indoor_str = str(row['실내시장_영향'])

    # 부호와 숫자 추출
    outside_val = float(outside_str.replace('%', '').replace('+', ''))
    indoor_val = float(indoor_str.replace('%', '').replace('+', ''))

    outside_vals.append(outside_val)
    traditional_vals.append(indoor_val)

bars1 = ax.bar(x - width/2, outside_vals, width,
               label='실외시장', color='#2196F3', alpha=0.8)
bars2 = ax.bar(x + width/2, traditional_vals, width,
               label='실내시장', color='#FF9800', alpha=0.8)

ax.set_xlabel('날씨 시나리오', fontsize=12, fontweight='bold')
ax.set_ylabel('영향도 (%)', fontsize=12, fontweight='bold')
ax.set_title('날씨별 시장 영향도 비교\n(전통시장이 날씨 변화에 덜 민감)',
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(df_weather['날씨조건'], rotation=45, ha='right', fontsize=10)
ax.legend(fontsize=11)
ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.grid(axis='y', alpha=0.3)

# 값 표시
for bars, vals in [(bars1, outside_vals), (bars2, traditional_vals)]:
    for bar, val in zip(bars, vals):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:+.0f}%', ha='center',
                va='bottom' if height > 0 else 'top',
                fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'E1_날씨별_영향도.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: E1_날씨별_영향도.png")
print()

# ===========================================================================
# E2. 취약 시장 우선순위 히트맵 (상위 20개)
# ===========================================================================
print("[E2] 취약 시장 우선순위 히트맵 (상위 20개)...")

df_vulnerable = pd.read_csv(DATA_DIR / "weather_vulnerable_priority_markets.csv", encoding='utf-8-sig')

# 취약도 관련 컬럼 선택 (실제 파일의 컬럼명 사용)
vuln_cols = ['버스접근성점수', '지하철접근성점수_정규화', '업종다양성점수', '날씨취약도']

# 상위 20개 시장 (날씨취약도 기준)
df_vuln_top20 = df_vulnerable.nlargest(20, '날씨취약도')

# 히트맵 데이터 준비
df_heatmap_vuln = df_vuln_top20.set_index('시장명')[vuln_cols]

# 정규화 (0-1)
df_heatmap_vuln_norm = df_heatmap_vuln.copy()
for col in df_heatmap_vuln_norm.columns:
    min_val = df_heatmap_vuln_norm[col].min()
    max_val = df_heatmap_vuln_norm[col].max()
    if max_val > min_val:
        df_heatmap_vuln_norm[col] = (df_heatmap_vuln_norm[col] - min_val) / (max_val - min_val)

fig, ax = plt.subplots(figsize=(10, 12))

sns.heatmap(df_heatmap_vuln_norm, annot=True, fmt='.2f', cmap='YlOrRd',
            cbar_kws={'label': '정규화 취약도 (0-1, 높을수록 취약)'},
            linewidths=0.5, linecolor='white',
            ax=ax)

ax.set_title('날씨 취약 시장 우선순위 (상위 20개)', fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel('취약 요인', fontsize=12, fontweight='bold')
ax.set_ylabel('시장명', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'E2_취약시장_우선순위_히트맵.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: E2_취약시장_우선순위_히트맵.png")
print()

# ===========================================================================
# 완료
# ===========================================================================
print("=" * 80)
print("1순위 시각화 생성 완료!")
print("=" * 80)
print(f"\n출력 폴더: {OUTPUT_DIR}")
print("\n생성된 파일:")
for file in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"  - {file.name}")
