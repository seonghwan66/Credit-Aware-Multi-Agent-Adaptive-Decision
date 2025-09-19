import os  # 파일 경로 생성/디렉토리 조작 등 OS 관련 유틸
import json  # 결과를 JSON 형식으로 저장/로드
import random  # 무작위 셔플 등 난수 관련
import argparse  # 커맨드라인 인자 파싱
from tqdm import tqdm  # 진행률(progress bar) 표시
from termcolor import cprint  # 컬러 텍스트 출력(현재 코드에서는 미사용)
from pptree import print_tree  # 트리 구조 출력(현재 코드에서는 미사용)
from prettytable import PrettyTable  # 표 형태 출력(현재 코드에서는 미사용)
from utils import (  # 프로젝트 내 유틸 함수/클래스 임포트
    Agent, Group, parse_hierarchy, parse_group_info, setup_model,
    load_data, create_question, determine_difficulty,
    process_basic_query, process_intermediate_query, process_advanced_query
)
from dotenv import load_dotenv  # .env 파일에서 환경변수 로드
load_dotenv()  # OpenAI API 키 등 환경변수 로딩(.env 파일 사용)

# 결과 계측용 임포트
import time, io, re, importlib, contextlib

# ===== [NEW] API Call 계측기 (아주 간단: 호출 횟수만 카운트) =================================
_GLOBAL_METER = {"api_calls": 0}
try:
    from openai import OpenAI as _OpenAIOriginal

    class CountingOpenAI(_OpenAIOriginal):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # chat.completions.create 호출을 래핑
            orig_create = self.chat.completions.create
            def wrapped_create(*a, **kw):
                _GLOBAL_METER["api_calls"] += 1
                return orig_create(*a, **kw)
            self.chat.completions.create = wrapped_create

    # utils 내부에서 사용하는 OpenAI 심볼을 계측 버전으로 대체
    _utils_mod = importlib.import_module("utils")
    _utils_mod.OpenAI = CountingOpenAI
except Exception:
    # OpenAI가 없는 환경이어도 실험은 돌아가도록 무시
    pass

# ===== [NEW] 로그 파싱 헬퍼: Agent 수 / 의견 교환(엔트로피 대용) =====
AGENT_ANY_RE = re.compile(r"Agent\s+(\d+)\s*\(")               # 'Agent N (' 등장 ID
AGENT_LINE_RE = re.compile(r"^\s*Agent\s+\d+\s*\([^)]+\)\s*")  # 발화 라인 시작 패턴

def count_agents_and_exchanges(log_text: str):
    """고유 Agent 수, 의견 교환 횟수(🤐 제외)를 카운트"""
    agent_ids = set(int(m.group(1)) for m in AGENT_ANY_RE.finditer(log_text or ""))
    exchanges = 0
    for line in (log_text or "").splitlines():
        if AGENT_LINE_RE.match(line) and "🤐" not in line:
            exchanges += 1
    return len(agent_ids), exchanges

# ===== COCOA: 단순 정답 비교 기반 accuracy 계산 (간소화 버전) =====
import re

def compute_cocoa_accuracy(final_decision, sample):
    """
    최종 응답(final_decision) 문자열에서 'Answer:' 또는 'Final Answer:' 뒤에 오는
    선택지(A~E) 한 글자를 찾아 sample['answer_idx']와 비교.
    반환값: 1.0(정답), 0.0(오답), None(판정불가)
    """
    try:
        text = str(final_decision)
        # "Answer: B" 또는 "Final Answer: C" 형태 탐지
        m = re.search(r'Answer:\s*([A-Z])', text, re.IGNORECASE)
        if not m:
            return None  # 패턴을 못 찾으면 판정불가

        pred_letter = m.group(1).upper()
        gt = sample.get('answer_idx')  # 정답 인덱스 (0-based)
        if gt is None:
            return None

        return 1.0 if ord(pred_letter) - ord("A") == int(gt) else 0.0
    except Exception:
        return None

# ====================================================================================
parser = argparse.ArgumentParser()  # 커맨드라인 인자 파서 생성
parser.add_argument('--dataset', type=str, default='medqa')  # 사용할 데이터셋 이름
parser.add_argument('--model', type=str, default='gpt-4o')  # 사용할 모델 이름
parser.add_argument('--difficulty', type=str, default='adaptive')  # 난이도 정책(basic/intermediate/advanced/adaptive)
parser.add_argument('--num_samples', type=int, default=5)  # 처리할 샘플 수 상한
parser.add_argument('--cocoa', action="store_true", help='COCOA 모듈 결과 저장 여부')
args = parser.parse_args()  # 인자 파싱 결과 객체

# ===========================모델 / 데이터==========================
model, client = setup_model(args.model)  # 모델/클라이언트 초기화
test_qa, examplers = load_data(args.dataset)  # 평가용 QA 데이터와 예시(exampler) 로드

agent_emoji = ['\U0001F468\u200D\u2695\uFE0F', '\U0001F468\U0001F3FB\u200D\u2695\uFE0F', '\U0001F469\U0001F3FC\u200D\u2695\uFE0F', '\U0001F469\U0001F3FB\u200D\u2695\uFE0F', '\U0001f9d1\u200D\u2695\uFE0F', '\U0001f9d1\U0001f3ff\u200D\u2695\uFE0F', '\U0001f468\U0001f3ff\u200D\u2695\uFE0F', '\U0001f468\U0001f3fd\u200D\u2695\uFE0F', '\U0001f9d1\U0001f3fd\u200D\u2695\uFE0F', '\U0001F468\U0001F3FD\u200D\u2695\uFE0F']  # 에이전트 표시용 이모지 목록
random.shuffle(agent_emoji)  # 이모지 순서 무작위화

results = [] # 최종 결과(예측/메타정보)를 누적할 리스트
skipped = [] # 스킵 로그
saved = 0

for no, sample in enumerate(tqdm(test_qa)):  # 진행률 표시와 함께 샘플 순회
    if saved == args.num_samples:  # 저장된 건수 기준으로 종료
        break
    
    print(f"\n[INFO] no: {no}")  # 현재 처리 중인 샘플 인덱스 출력
    question, img_path = create_question(sample, args.dataset)  # 샘플에서 질문 문자열(및 이미지 경로) 생성
    difficulty = determine_difficulty(question, args.difficulty)  # 질문과 정책에 따라 난이도 결정
    print(f"difficulty: {difficulty}")  # 결정된 난이도 출력

    # ===== [NEW] per-question API call delta & time 측정 & 로그 캡처 =====
    api_calls_before = _GLOBAL_METER["api_calls"]
    buf = io.StringIO()
    final_decision = None
    # ==================================================================
    
    try:
        with contextlib.redirect_stdout(buf):
            t0 = time.perf_counter()
            if difficulty == 'basic':
                final_decision = process_basic_query(question, examplers, args.model, args)
            elif difficulty == 'intermediate':
                final_decision = process_intermediate_query(question, examplers, args.model, args)
            elif difficulty == 'advanced':
                final_decision = process_advanced_query(question, args.model, args)
            convergence_time_s = time.perf_counter() - t0
    except Exception as e:
        print(f"[ERROR] Case {no} failed during processing: {e}")
        final_decision = None
        convergence_time_s = None
    
    # ==== 캡쳐된 로그를 화면에도 그대로 보여주기 ====
    log_text = buf.getvalue()
    if log_text:
        print(log_text)
    # ========================================
        
    if final_decision is None:
        print(f"[INFO] Case {no} skipped due to recruitment/interaction failure.\n")
        skipped.append({"no": no, "reason": "recruitment/interaction failure"})
        continue
    
    # ===== [NEW] per-question API call 수 / Agent 수 / 의견 교환 =====
    api_calls_after = _GLOBAL_METER["api_calls"]
    api_calls_this_q = api_calls_after - api_calls_before

    # Agent 수 / 의견 교환 횟수(로그 기반)
    agent_count, opinion_exchanges = count_agents_and_exchanges(log_text)
    # ==============================================================

    record = {
        'question': question,  # 최종 생성된 질문 텍스트
        'label': sample['answer_idx'],  # 정답 인덱스(정답 라벨)
        'answer': sample['answer'],  # 정답 텍스트
        'options': sample['options'],  # 보기(선택지) dict
        'response': final_decision,  # 모델(파이프라인) 최종 응답
        'difficulty': difficulty,  # 사용된 난이도
        'api_calls': api_calls_this_q, # 질문 1건에 발생한 API Call 수
        'convergence_time_s': convergence_time_s, # 질문 시작~최종 답변까지 경과 시간
        'agent_count': agent_count, # 참여한 고유 Agent 수
        'opinion_exchanges': opinion_exchanges # 의견 교환 횟수(침묵 제외)
        }
    saved += 1

    if args.cocoa:
        record['cocoa'] = {
            "accuracy": compute_cocoa_accuracy(final_decision, sample),
            "entropy_proxy": opinion_exchanges,
            "time_s": convergence_time_s,
            "marginal_impact": None,
            "reward": None
        }

# Save results
path = os.path.join(os.getcwd(), 'output')  # 현재 작업 디렉토리 아래 output 경로 생성

with open(f'output/{args.model}_{args.dataset}_{args.difficulty}_cocoa_0910.json', 'w') as file:  # 결과 파일 경로/이름 구성 후 쓰기 모드로 오픈
    json.dump(results, file, indent=4)  # results를 사람이 읽기 좋은 들여쓰기로 JSON 저장

# Skip results
if skipped:
    with open(
        f'output/{args.model}_{args.dataset}_{args.difficulty}_skipped_cocoa_0910.json', 'w'
    ) as f:
        json.dump(skipped, f, indent = 4)