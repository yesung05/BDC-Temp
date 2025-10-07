"""
빠진 PPT 시각화 생성 스크립트
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

# 경로 설정
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "results" / "external_factors"
OUTPUT_DIR = BASE_DIR / "visualizations" / "missing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("="*80)
print("빠진 시각화 생성 - PPT 콘텐츠 기반")
print("="*80)
print()

# ===========================================================================
# P13-1. 정책 비교 매트릭스 (테이블)
# ===========================================================================
print("[P13-1] 정책 비교 매트릭스...")

fig, ax = plt.subplots(figsize=(14, 8))
ax.axis('tight')
ax.axis('off')

# 테이블 데이터
table_data = [
    ['유형', '개수', '문제', '정책 방향', '주요 내용', '예산 비중'],
    ['④잠재력', '52개\n(15.9%)', 'MZ↑↑\n점포↓', '공급 확대', '청년창업 지원\n임대료 안정화', '26%\n(100억)'],
    ['②과열/위험', '96개\n(29.4%)', '점포↑\nMZ↓', '창업 억제', '신규창업 축소\n기존상인 지원', '5%\n(20억)'],
    ['③쇠퇴', '115개\n(35.2%)', '점포↓\nMZ↓', '도시재생', '낙후시장 재생\n시설현대화', '66%\n(250억)'],
    ['①활성화', '64개\n(19.6%)', '이미\n성공', '모델 확산', '성공요인 분석\n벤치마킹', '3%\n(10억)']
]

# 색상 설정
colors = [['#E8E8E8']*6]  # 헤더
colors.append(['#E3F2FD', '#E3F2FD', '#E3F2FD', '#E3F2FD', '#E3F2FD', '#E3F2FD'])  # 잠재력
colors.append(['#FFF3E0', '#FFF3E0', '#FFF3E0', '#FFF3E0', '#FFF3E0', '#FFF3E0'])  # 과열
colors.append(['#FFEBEE', '#FFEBEE', '#FFEBEE', '#FFEBEE', '#FFEBEE', '#FFEBEE'])  # 쇠퇴
colors.append(['#E8F5E9', '#E8F5E9', '#E8F5E9', '#E8F5E9', '#E8F5E9', '#E8F5E9'])  # 활성화

table = ax.table(cellText=table_data, cellLoc='center', loc='center',
                cellColours=colors,
                colWidths=[0.12, 0.12, 0.15, 0.15, 0.28, 0.18])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 3)

# 헤더 스타일
for i in range(6):
    table[(0, i)].set_text_props(weight='bold', size=12)

ax.set_title('유형별 맞춤 정책 비교 매트릭스', fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P13_정책비교_매트릭스.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P13_정책비교_매트릭스.png")
print()

# ===========================================================================
# P13-2. 우선순위별 타임라인
# ===========================================================================
print("[P13-2] 우선순위별 타임라인...")

fig, ax = plt.subplots(figsize=(12, 6))

# 간트 차트 데이터
tasks = ['④잠재력\n(52개)', '②과열/위험\n(96개)', '③쇠퇴\n(115개)', '①활성화\n(64개)']
starts = [0, 3, 0, 9]  # 시작 월
durations = [12, 6, 12, 12]  # 기간 (개월)
colors_gantt = ['#2196F3', '#FF9800', '#F44336', '#4CAF50']
priorities = ['1순위\n(투자효과↑)', '2순위\n(긴급대응)', '3순위\n(장기투자)', '4순위\n(모델확산)']

for i, (task, start, duration, color, priority) in enumerate(zip(tasks, starts, durations, colors_gantt, priorities)):
    ax.barh(i, duration, left=start, height=0.6,
           color=color, alpha=0.7, edgecolor='black', linewidth=1.5)

    # 우선순위 텍스트
    ax.text(start + duration/2, i, priority,
           ha='center', va='center', fontsize=10, fontweight='bold', color='white')

ax.set_yticks(range(len(tasks)))
ax.set_yticklabels(tasks, fontsize=11)
ax.set_xlabel('실행 기간 (개월)', fontsize=12, fontweight='bold')
ax.set_title('유형별 정책 실행 타임라인\n(총 12개월)', fontsize=14, fontweight='bold', pad=20)
ax.set_xlim(0, 12)
ax.set_xticks(range(0, 13, 3))
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P13_우선순위별_타임라인.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P13_우선순위별_타임라인.png")
print()

# ===========================================================================
# P14. 시장별 예상 효과
# ===========================================================================
print("[P14] 시장별 예상 효과...")

fig, ax = plt.subplots(figsize=(10, 14))  # 세로로 길게 변경

categories = ['④잠재력\n(52개, 점포 10-20% 확대)',
              '②과열/위험\n(96개)',
              '③쇠퇴\n(15개 재생, 1년 목표)',
              '①활성화\n(20개 확산)']
effects = [40, 15, 10, 25]  # MZ매출 증가율 (%) - 실제 데이터 기반 수정
colors_effect = ['#2196F3', '#FF9800', '#F44336', '#4CAF50']

bars = ax.bar(categories, effects, color=colors_effect, alpha=0.7, edgecolor='black', linewidth=1.5)

# 값 표시
for bar, effect in zip(bars, effects):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
           f'+{effect}%',
           ha='center', va='bottom', fontsize=16, fontweight='bold')

ax.set_ylabel('MZ매출 증가율 (%)', fontsize=14, fontweight='bold')
ax.set_title('유형별 정책 시행 후 예상 효과 (1년 목표)\n실제 데이터 기반 현실적 추정',
            fontsize=16, fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim(0, max(effects)*1.3)

# 설명 텍스트 (실제 근거 반영)
explanations = [
    '점포당 MZ매출 +26.43%\n공급 부족 증명\n점포 확대 시 +40%',
    '점포당 MZ매출 -18.42%\n과잉 공급 증명\n경쟁 완화로 반전',
    '현재 -18.7% 감소\n감소세 반전 목표\n5년 목표: +80%',
    '점포당 MZ매출 +7.52%\n건강한 성장세\n벤치마킹으로 2배'
]

# 설명 텍스트 위치 조정 (세로 길이에 맞춰)
for i, (bar, exp) in enumerate(zip(bars, explanations)):
    ax.text(bar.get_x() + bar.get_width()/2., effects[i]/2,
           exp, ha='center', va='center', fontsize=10,
           bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black', linewidth=1))

# X축 레이블 크기 조정
ax.tick_params(axis='x', labelsize=11)
ax.tick_params(axis='y', labelsize=12)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P14_시장별_예상효과.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P14_시장별_예상효과.png")
print()

# ===========================================================================
# P15. 단계별 타임라인
# ===========================================================================
print("[P15] 단계별 타임라인...")

fig, ax = plt.subplots(figsize=(14, 6))

# 3단계 간트 차트
phases = ['Phase 1\n준비 단계', 'Phase 2\n실행 단계', 'Phase 3\n평가 단계']
starts_phase = [0, 3, 15]
durations_phase = [3, 12, 6]
colors_phase = ['#FFC107', '#2196F3', '#4CAF50']

for i, (phase, start, duration, color) in enumerate(zip(phases, starts_phase, durations_phase, colors_phase)):
    ax.barh(i, duration, left=start, height=0.5,
           color=color, alpha=0.7, edgecolor='black', linewidth=2)

    # 기간 텍스트
    ax.text(start + duration/2, i, f'{duration}개월',
           ha='center', va='center', fontsize=12, fontweight='bold', color='white')

# 세부 내용 텍스트
details = [
    '시장 세부 진단\n정책 설계\n예산 확정',
    '④잠재력: 청년창업\n②과열: 경영컨설팅\n③쇠퇴: 도시재생\n①활성화: 벤치마킹',
    '효과 모니터링\nKPI 측정\n차기 정책 수립'
]

for i, detail in enumerate(details):
    ax.text(21, i, detail, ha='left', va='center', fontsize=9,
           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

ax.set_yticks(range(len(phases)))
ax.set_yticklabels(phases, fontsize=11, fontweight='bold')
ax.set_xlabel('실행 기간 (개월)', fontsize=12, fontweight='bold')
ax.set_title('정책 실행 단계별 타임라인 (총 21개월)', fontsize=14, fontweight='bold', pad=20)
ax.set_xlim(0, 27)
ax.set_xticks(range(0, 28, 3))
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P15_단계별_타임라인.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P15_단계별_타임라인.png")
print()

# ===========================================================================
# P17. 리스크 매트릭스
# ===========================================================================
print("[P17] 리스크 매트릭스...")

fig, ax = plt.subplots(figsize=(10, 8))

# 리스크 데이터
risks = ['젠트리피케이션', '효과 지연', '상인 반발', '예산 부족']
probability = [2, 3, 2, 1]  # 발생 가능성 (1=낮음, 2=중, 3=높음)
impact = [3, 2, 2, 3]  # 영향도 (1=낮음, 2=중, 3=높음)
colors_risk = ['#F44336', '#FF9800', '#FFC107', '#2196F3']
sizes = [500, 400, 300, 500]

for i, (risk, prob, imp, color, size) in enumerate(zip(risks, probability, impact, colors_risk, sizes)):
    ax.scatter(prob, imp, s=size, c=color, alpha=0.6, edgecolors='black', linewidth=2)
    ax.annotate(risk, (prob, imp), fontsize=11, fontweight='bold',
               ha='center', va='center')

ax.set_xlabel('발생 가능성', fontsize=12, fontweight='bold')
ax.set_ylabel('영향도', fontsize=12, fontweight='bold')
ax.set_title('리스크 평가 매트릭스\n(크기 = 우선순위)', fontsize=14, fontweight='bold', pad=20)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(['낮음', '중', '높음'], fontsize=11)
ax.set_yticks([1, 2, 3])
ax.set_yticklabels(['낮음', '중', '높음'], fontsize=11)
ax.set_xlim(0.5, 3.5)
ax.set_ylim(0.5, 3.5)
ax.grid(True, alpha=0.3, linestyle='--')

# 사분면 배경 색상
ax.axhspan(2.5, 3.5, 2.5, 3.5, alpha=0.1, color='red')
ax.axhspan(2.5, 3.5, 1.5, 2.5, alpha=0.1, color='orange')
ax.axhspan(1.5, 2.5, 2.5, 3.5, alpha=0.1, color='orange')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P17_리스크_매트릭스.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P17_리스크_매트릭스.png")
print()

# ===========================================================================
# P18-1. 시나리오별 비교
# ===========================================================================
print("[P18-1] 시나리오별 비교...")

fig, ax = plt.subplots(figsize=(12, 7))

years = [0, 1, 2, 3, 4, 5]
scenario_bau = [100, 95, 90, 85, 80, 75]  # 현 정책 유지
scenario_custom = [100, 110, 125, 145, 170, 200]  # 맞춤형 정책
scenario_uniform = [100, 102, 104, 106, 108, 110]  # 획일적 지원

ax.plot(years, scenario_bau, marker='o', linewidth=3, label='시나리오 1: 현 정책 유지 (BAU)',
       color='#F44336', linestyle='--')
ax.plot(years, scenario_custom, marker='s', linewidth=3, label='시나리오 2: 맞춤형 정책 (본 제안)',
       color='#4CAF50', linestyle='-')
ax.plot(years, scenario_uniform, marker='^', linewidth=3, label='시나리오 3: 획일적 지원',
       color='#FF9800', linestyle='-.')

# 값 표시
for i, year in enumerate(years):
    if year % 2 == 0:  # 짝수 연도만
        ax.text(year, scenario_bau[i]-5, f'{scenario_bau[i]}', ha='center', fontsize=9)
        ax.text(year, scenario_custom[i]+5, f'{scenario_custom[i]}', ha='center', fontsize=9, fontweight='bold')
        ax.text(year, scenario_uniform[i]-5, f'{scenario_uniform[i]}', ha='center', fontsize=9)

ax.set_xlabel('연도', fontsize=12, fontweight='bold')
ax.set_ylabel('활성화 시장 지수 (현재=100)', fontsize=12, fontweight='bold')
ax.set_title('정책 시나리오별 5년 후 예상 효과 비교', fontsize=14, fontweight='bold', pad=20)
ax.legend(fontsize=11, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim(-0.3, 5.3)
ax.set_ylim(60, 220)

# 주석
ax.annotate('맞춤형 정책 시\n효과 3배↑',
           xy=(5, 200), xytext=(3.5, 180),
           arrowprops=dict(arrowstyle='->', color='green', lw=2),
           fontsize=11, fontweight='bold', color='green',
           bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P18_시나리오별_비교.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P18_시나리오별_비교.png")
print()

# ===========================================================================
# P18-2. 5년 후 예상 분포
# ===========================================================================
print("[P18-2] 5년 후 예상 분포...")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 현재 분포
current_dist = [64, 96, 115, 52]
labels = ['①활성화', '②과열/위험', '③쇠퇴', '④잠재력']
colors_quad = ['#4CAF50', '#FF9800', '#F44336', '#2196F3']

def make_autopct(values):
    def my_autopct(pct):
        total = sum(values)
        val = int(round(pct*total/100.0))
        return f'{val}개\n({pct:.1f}%)'
    return my_autopct

ax1.pie(current_dist, labels=labels, colors=colors_quad, autopct=make_autopct(current_dist),
       startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
ax1.set_title('현재 (2024년)\n총 327개 시장', fontsize=13, fontweight='bold')

# 5년 후 예상 분포 (맞춤형 정책 시행)
future_dist = [120, 60, 90, 57]  # 활성화↑, 과열↓, 쇠퇴↓, 잠재력↑
ax2.pie(future_dist, labels=labels, colors=colors_quad, autopct=make_autopct(future_dist),
       startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
ax2.set_title('5년 후 예상 (2029년)\n맞춤형 정책 시행 시', fontsize=13, fontweight='bold')

plt.suptitle('맞춤형 정책 시행에 따른 시장 분포 변화 예측',
            fontsize=15, fontweight='bold', y=1.02)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'P18_5년후_예상분포.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  저장: P18_5년후_예상분포.png")
print()

# ===========================================================================
# 완료
# ===========================================================================
print("="*80)
print("빠진 시각화 생성 완료!")
print("="*80)
print()
print(f"저장 위치: {OUTPUT_DIR}")
print()
print("생성된 파일:")
print("  - P13_정책비교_매트릭스.png")
print("  - P13_우선순위별_타임라인.png")
print("  - P14_시장별_예상효과.png")
print("  - P15_단계별_타임라인.png")
print("  - P17_리스크_매트릭스.png")
print("  - P18_시나리오별_비교.png")
print("  - P18_5년후_예상분포.png")
