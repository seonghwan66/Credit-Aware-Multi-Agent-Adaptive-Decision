import matplotlib.pyplot as plt  # matplotlib의 pyplot 모듈을 불러와 그래프와 도형을 그리기 위해 사용
from matplotlib.patches import FancyBboxPatch, ArrowStyle  # 도형(박스)과 화살표 스타일을 사용하기 위해 불러옴
import matplotlib.patches as mpatches  # 다양한 도형 객체를 쉽게 사용할 수 있도록 불러옴

# 박스(사각형 모양의 도형)를 그리는 함수 정의
def add_box(ax, xy, width, height, text, fc="#e0f7fa", ec="#006064", fontsize=10):
    box = FancyBboxPatch(  # 둥근 모서리를 가진 박스를 생성
        xy, width, height,  # (x, y) 좌표, 폭, 높이
        boxstyle="round,pad=0.02",  # 박스 스타일: 둥근 모서리 + 내부 여백(padding)
        fc=fc, ec=ec, lw=1.5  # 채우기 색(foreground color), 테두리 색(edge color), 테두리 두께
    )
    ax.add_patch(box)  # 축(ax)에 박스를 추가
    ax.text(  # 박스 중앙에 텍스트 추가
        xy[0] + width/2, xy[1] + height/2, text,  # 박스 중심 좌표
        ha='center', va='center', fontsize=fontsize  # 수평/수직 정렬, 글자 크기
    )

# 두 점(start → end)을 연결하는 화살표를 그리는 함수 정의
def add_arrow(ax, start, end):
    ax.annotate(  # 화살표 주석 추가
        "",  # 텍스트 없이 화살표만 그리기
        xy=end, xycoords='data',  # 끝점 좌표, 데이터 좌표계 기준
        xytext=start, textcoords='data',  # 시작점 좌표, 데이터 좌표계 기준
        arrowprops=dict(  # 화살표 속성 설정
            arrowstyle=ArrowStyle("Simple", head_width=1, head_length=2),  # 화살표 모양 및 크기
            color="#004d40", lw=1.5  # 화살표 색상, 선 두께
        )
    )

# 전체 그림과 축 생성
fig, ax = plt.subplots(figsize=(10,6))  # 10x6 크기의 캔버스 생성
ax.set_xlim(0, 10)  # x축 범위 설정
ax.set_ylim(0, 8)   # y축 범위 설정
ax.axis('off')      # 축 눈금과 테두리 제거

# 입력 데이터 박스들 생성
add_box(ax, (0.5, 6), 2, 0.8, "Medical QA\n(Text)")  # 의료 QA 데이터
add_box(ax, (0.5, 4.8), 2, 0.8, "PMC-VQA\n(Image+Text)")  # PMC-VQA 데이터
add_box(ax, (0.5, 3.6), 2, 0.8, "DDXPlus / SymCat\n(Text)")  # 진단 관련 데이터
add_box(ax, (0.5, 2.4), 2, 0.8, "MIMIC-CXR\n(Image+Text)")  # 흉부 X-ray 데이터

# 프레임워크 주요 처리 흐름 박스 생성
add_box(ax, (3.5, 5), 3, 1, "CAMAD Framework\n(MDAgents + GPT-4o)", fc="#fff3e0", ec="#e65100", fontsize=11)  # CAMAD 프레임워크
add_box(ax, (3.5, 3.2), 3, 1, "Memory-guided\nDynamic Team Retrieval", fc="#f1f8e9", ec="#33691e")  # 메모리 기반 팀 검색
add_box(ax, (3.5, 1.4), 3, 1, "COCOA Marginal Impact\n+ Credit Assignment", fc="#ede7f6", ec="#4527a0")  # COCOA 기반 성과 분석
add_box(ax, (7.5, 3.2), 2, 1, "Reward Function\n(Accuracy + ΔEntropy - Turns)", fc="#ffebee", ec="#b71c1c")  # 보상 함수

# 출력 박스 생성
add_box(ax, (7.5, 5), 2, 1, "Final Answer\n+ Metrics", fc="#e8eaf6", ec="#1a237e")  # 최종 결과 출력

# 입력 데이터 → 프레임워크 흐름 화살표
add_arrow(ax, (2.5, 6.4), (3.5, 5.8))  # Medical QA → CAMAD
add_arrow(ax, (2.5, 5.2), (3.5, 5.4))  # PMC-VQA → CAMAD
add_arrow(ax, (2.5, 4.0), (3.5, 5.2))  # DDXPlus → CAMAD
add_arrow(ax, (2.5, 2.8), (3.5, 5.0))  # MIMIC-CXR → CAMAD

# 프레임워크 내부 흐름 화살표
add_arrow(ax, (6.5, 5.5), (7.5, 5.5))  # CAMAD → 최종 결과
add_arrow(ax, (5, 5), (5, 4.2))        # CAMAD → Memory-guided Retrieval
add_arrow(ax, (5, 3.2), (5, 2.4))      # Memory-guided Retrieval → COCOA 분석
add_arrow(ax, (6.5, 3.7), (7.5, 3.7))  # Memory-guided Retrieval → 보상 함수

# 레이아웃 조정 후 그림 출력
plt.tight_layout()  # 레이아웃 자동 조정
plt.show()  # 최종 플롯 출력
