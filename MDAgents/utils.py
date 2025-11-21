import os
import json
import random
import time
from tqdm import tqdm
from prettytable import PrettyTable 
from termcolor import cprint
from pptree import Node
import google.generativeai as genai
from openai import OpenAI
from pptree import *
# from team_retrieval import recruitment_with_memory_hint # 메모리 기반 팀 검색 기능

# 개별 전문가 역할 수행, 질의의 대해 응답 생성
class Agent:
    # 모델 설정 및 프롬프트 초기화
    def __init__(self, instruction, role, examplers=None, model_info='gpt-4o-mini', img_path=None):
        self.instruction = instruction # 프롬프트
        self.role = role # 역할
        self.model_info = model_info # 사용할 모델명(gpt-4o)
        self.img_path = img_path # 이미지 입력이 필요한 경우 경로 저장

        if self.model_info == 'gemini-pro': # gemini-pro 사용 시, 모델 로딩 및 채팅 세션 초기화
            self.model = genai.GenerativeModel('gemini-pro')
            self._chat = self.model.start_chat(history=[])
        elif self.model_info in ['gpt-3.5', 'gpt-4', 'gpt-4o', 'gpt-4o-mini']: # OpenAI 기반 모델 사용 시
            self.client = OpenAI(api_key=os.environ['openai_api_key']) # API key로 클라이언트 연결
            self.messages = [ # 시스템 메시지부터 메시지 history 초기화
                {"role": "system", "content": instruction},
            ]
            if examplers is not None: # 예시 질답(few-shot)이 존재하면 history에 추가
                for exampler in examplers:
                    self.messages.append({"role": "user", "content": exampler['question']})
                    self.messages.append({"role": "assistant", "content": exampler['answer'] + "\n\n" + exampler['reason']})

    # 모델 메시지에 대한 응답 생성
    def chat(self, message, img_path=None, chat_mode=True):
        # gemini-pro 모델 사용 시 응답 생성
        if self.model_info == 'gemini-pro':
            for _ in range(10): # 최대 10번 시도
                try:
                    response = self._chat.send_message(message, stream=True) # 스트리밍 응답
                    responses = ""
                    for chunk in response: # chunk 단위로 이어붙이기
                        responses += chunk.text + "\n"
                    return responses
                except:
                    continue # 실패 시 재시도
            return "Error: Failed to get response from Gemini." # 싪패 메시지

        # OpenAI 모델 사용 시 응답 생성
        elif self.model_info in ['gpt-3.5', 'gpt-4', 'gpt-4o', 'gpt-4o-mini']:
            self.messages.append({"role": "user", "content": message}) # 대화 기록에 사용자 메시지 추가
            
            if self.model_info == 'gpt-3.5': # 모델 이름 설정
                model_name = "gpt-3.5-turbo"
            else: # gpt-4, gpt
                model_name = "gpt-4o-mini"

            # 실제 API 호출하여 응답 생성
            response = self.client.chat.completions.create(
                model=model_name,
                messages=self.messages
            )

            # 응답 메시지 기록에 저장
            self.messages.append({"role": "assistant", "content": response.choices[0].message.content})
            return response.choices[0].message.content # 최종 응답 반환

    # 다양한 temperature에서의 응답 테스트용
    def temp_responses(self, message, img_path=None):
        if self.model_info in ['gpt-3.5', 'gpt-4', 'gpt-4o', 'gpt-4o-mini']:      
            self.messages.append({"role": "user", "content": message}) # 질문 추가
            
            temperatures = [0.0] # 테스트할 temperature 리스트
            
            responses = {}
            # 각 temperature에 대해 응답 생성
            for temperature in temperatures:
                if self.model_info == 'gpt-3.5':
                    model_info = 'gpt-3.5-turbo'
                else:
                    model_info = 'gpt-4o-mini'
                response = self.client.chat.completions.create(
                    model=model_info,
                    messages=self.messages,
                    temperature=temperature,
                )
                
                responses[temperature] = response.choices[0].message.content # 결과 저장
                
            return responses # temperature 별 응답 반환
        
        # gemini 모델 응답 처리
        elif self.model_info == 'gemini-pro':
            response = self._chat.send_message(message, stream=True)
            responses = ""
            for chunk in response:
                responses += chunk.text + "\n"
            return responses

# 여러 Agent로 구성된 협업 그룹 정의
class Group:
    # 구성원 설정 초기화
    def __init__(self, goal, members, question, examplers=None):
        self.goal = goal # 그룹의 목표 설정
        self.members = [] # 구성원을 저장할 리스트 초기화
        for member_info in members: # 입력된 구성원 목록을 하나씩 처리
            # 각 구성원의 역할과 전문성을 바탕으로 agent 인스턴스 생성
            _agent = Agent('You are a {} who {}.'.format(member_info['role'], member_info['expertise_description'].lower()), role=member_info['role'], model_info='gpt-4o-mini')
            # 에이전트에게 본인의 역할과 전문성을 알려주는 시스템 메시지 전달
            _agent.chat('You are a {} who {}.'.format(member_info['role'], member_info['expertise_description'].lower()))
            self.members.append(_agent) # 에이전트를 구성원 리스트에 추가
        self.question = question # 그룹이 풀고자하는 질문 저장
        self.examplers = examplers # 예시 답안 저장

    # 그룹 내부 상호작용 시뮬레이션 (lead-agent 중심 내부 협의)
    def interact(self, comm_type, message=None, img_path=None):
        # 빈 그룹 방어
        if not getattr(self, "members", []):
            raise ValueError(f"Group '{getattr(self, 'goal', 'unknown')}' has no members.") # 상위 로직에서 이 예외를 캐치하여 '해당 케이스 스킵'으로 처리 가능하게 함.
         
        if comm_type == 'internal': # 내부 협의일 경우 아래 로직 실행
            lead_member = None # 리더 역할 에이전트를 저장할 변수
            assist_members = [] # 보조 에이전트들을 저장할 리스트
            for member in self.members:
                member_role = member.role

                if 'lead' in member_role.lower():
                    lead_member = member # 리더
                else:
                    assist_members.append(member) # 보조

            if lead_member is None:
                lead_member = assist_members[0] # 리더가 없으면 첫 번째 보조 에이전트를 리더로 설정
            
            # 리더에게 줄 프롬프트 시작 문장 생성
            delivery_prompt = f'''You are the lead of the medical group which aims to {self.goal}. You have the following assistant clinicians who work for you:'''
            
            for a_mem in assist_members:
                delivery_prompt += "\n{}".format(a_mem.role) # 보조 에이전트의 역할 나열
                
            # 리더가 각 보조 에이전트에게 어떤 조사가 필요한지 요약하게 지시하는 프롬프트 완성
            delivery_prompt += "\n\nNow, given the medical query, provide a short answer to what kind investigations are needed from each assistant clinicians.\nQuestion: {}".format(self.question)
            try:
                delivery = lead_member.chat(delivery_prompt) # 리더가 응답 생성
            except:
                delivery = assist_members[0].chat(delivery_prompt) # 오류 발생 시 첫 보조 에이전트가 대신 수행

            investigations = [] # 각 보조 에이전트의 응답을 저장할 리스트
            
            for a_mem in assist_members: # 각 보조 에이전트에게 리더의 지시를 전달하고, 각자 전문성에 맞는 조사 내용을 요약해서 받음.
                investigation = a_mem.chat("You are in a medical group where the goal is to {}. Your group lead is asking for the following investigations:\n{}\n\nPlease remind your expertise and return your investigation summary that contains the core information.".format(self.goal, delivery))
                investigations.append([a_mem.role, investigation])
            
            gathered_investigation = ""
            for investigation in investigations: # 각 조사 내용을 역할별로 정리해서 문자열로 합침.
                gathered_investigation += "[{}]\n{}\n".format(investigation[0], investigation[1])

            if self.examplers is not None: # 예시가 있다면 그것을 포함하여 리더에게 최종 판단 요청
                investigation_prompt = f"""The gathered investigation from your asssitant clinicians is as follows:\n{gathered_investigation}.\n\nNow, after reviewing the following example cases, return your answer to the medical query among the option provided:\n\n{self.examplers}\nQuestion: {self.question}"""
            else:
                investigation_prompt = f"""The gathered investigation from your asssitant clinicians is as follows:\n{gathered_investigation}.\n\nNow, return your answer to the medical query among the option provided.\n\nQuestion: {self.question}"""

            response = lead_member.chat(investigation_prompt) # 최종 리더 응답 생성

            return response # 응답 반환

        elif comm_type == 'external': # 외부 상호작용은 아직 미정의
            return

# 전문가 간 계층 구조를 트리 구조로 파싱
def parse_hierarchy(info, emojis):
    # 계층 정보가 없거나 잘못된 경우 필터링 포함
    moderator = Node('moderator (\U0001F468\u200D\u2696\uFE0F)')
    agents = [moderator] # 모든 에이전트의 상위 노드로 사용할 moderator 저장

    count = 0 # 이모지 인덱스를 위한 count
    for expert, hierarchy in info: # 각 전문가 이름과 계층 정보 순회
        try:
            expert = expert.split('-')[0].split('.')[1].strip() # 이름에서 불필요한 구문 제거
        except:
            expert = expert.split('-')[0].strip() # 포맷이 다를 경우 예외 처리

        if not hierarchy: # 계층 정보가 없을 경우 독립으로 간주
            hierarchy = 'Independent'

        if 'independent' not in hierarchy.lower():
            # --- [1] 잘못된 계층 정보 걸러내기 ---
            if ">" not in hierarchy:
                print(f"[WARN] Skipping malformed hierarchy: '{hierarchy}' for expert: '{expert}'")
                continue # 계층 구분자가 없으면 무시

            parts = hierarchy.split(">")
            if len(parts) < 2:
                print(f"[WARN] Invalid hierarchy format: '{hierarchy}'")
                continue # 구분자는 있지만 유효하지 않으면 무시

            parent = parts[0].strip() # 부모 에이전트 이름 호출
            child = parts[1].strip() # 자식 에이전트 이름 호출

            # --- [2] 계층 구조가 유효한 경우 부모 에이전트 탐색 및 연결 ---
            matched = False # 부모가 존재하는지 확인하기 위한 플래그
            for agent in agents:
                if agent.name.split("(")[0].strip().lower() == parent.lower():
                    child_agent = Node(f"{child} ({emojis[count]})", agent) # 부모에 연결된 자식 노드 생성
                    agents.append(child_agent) # 에이전트 목록에 추가
                    matched = True # 부모 찾음.
                    break
                
            # --- [3] 부모 에이전트가 존재하지 않는 경우 경고 로그 출력 ---
            if not matched:
                print(f"[WARN] Parent '{parent}' not found in existing agents for child '{child}'")

        else:
            agent = Node(f"{expert} ({emojis[count]})", moderator) # 독립적인 에이전트는 moderator 아래로 연결
            agents.append(agent)

        count += 1 # 다음 이모지를 위한 카운트 증가

    return agents # 생성된 전체 트리 노드 반환

parse_stats = {"parsed": 0, "skipped": 0}

def parse_group_info(group_info):
    print("[DEBUG] Raw group_info:", group_info)

    lines = group_info.split('\n')
    parsed_info = {'group_goal': '', 'members': []}

    try:
        parsed_info['group_goal'] = "".join(lines[0].split('-')[1:]).strip()
    except Exception as e:
        print("[WARN] group_goal parse failed:", e, " | line:", lines[0])

    for line in lines[1:]:
        if not line.startswith("Member"):
            print("[DEBUG] Skip line (not Member):", line)
            parse_stats["skipped"] += 1
            continue

        member_info = line.split(':')
        if len(member_info) < 2:
            print("[WARN] Cannot split Member line with ':' :", line)
            parse_stats["skipped"] += 1
            continue

        member_role_description = member_info[1].split('-', 1)
        member_role = member_role_description[0].strip()
        member_expertise = member_role_description[1].strip() if len(member_role_description) > 1 else ''
        parsed_info['members'].append({'role': member_role, 'expertise_description': member_expertise})
        parse_stats["parsed"] += 1

    print("[DEBUG] Parsed result:", parsed_info)
    return parsed_info

def print_parse_stats():
    print(f"[RESULT] Parsed members: {parse_stats['parsed']}, Skipped lines: {parse_stats['skipped']}")

    """
    def parse_group_info(group_info):
        lines = group_info.split('\n')
        
        parsed_info = {
            'group_goal': '',
            'members': []
        }

        parsed_info['group_goal'] = "".join(lines[0].split('-')[1:])
        
        for line in lines[1:]:
            if line.startswith('Member'):
                member_info = line.split(':')
                member_role_description = member_info[1].split('-')
                
                member_role = member_role_description[0].strip()
                member_expertise = member_role_description[1].strip() if len(member_role_description) > 1 else ''
                
                parsed_info['members'].append({
                    'role': member_role,
                    'expertise_description': member_expertise
                })
        
        return parsed_info
    """
# ==== [COCOA helpers] =========================================================
from typing import List, Dict, Any

def _extract_json_block(s: str) -> str:
    """응답 문자열에서 첫 번째 JSON 블록만 안전하게 추출."""
    if not s: # 입력 문자열이 비어있으면 빈 문자열 반환
        return ""
    start = s.find("{") # '{' 첫 위치 찾기
    end = s.rfind("}") # '}' 마지막 위치 찾기
    return s[start:end+1] if start != -1 and end != -1 and end > start else s
    # 시작과 끝이 올바르면 json 블록만 잘라서 반환, 아니면 원문 반환

def _safe_json_loads(s: str):
    """JSON 파싱 with 예외 억제."""
    try:
        return json.loads(s), None # 정상 파싱되면 (데이터, 에러 없음) 반환
    except Exception as e: # 파싱 실패 시
        return None, e # (None, 예외객체) 반환

def collect_round_utterances(interaction_log: Dict[str, Any],
                             round_name: str,
                             medical_agents: List[Any]) -> List[Dict[str, Any]]:
    """
    한 라운드에서 각 에이전트가 남긴 발언(타겟별 발언들을 묶어서) 리스트로 수집.
    - 반환: [{agent_index, agent_role, text}, ...]
    """
    num_agents = len(medical_agents) # 참여한 에이전트 수
    utterances = [] # 최종 결과 저장 리스트
    # Turn 사전 순회
    for i in range(1, num_agents+1): # 에이전트 인덱스 1~n까지 반복
        buf = [] # 현재 에이전트의 발언들을 임시 저장할 버퍼
        
        # 각 Turn에 대해 i가 소스인 모든 발언 모으기
        for turn_name, turn_payload in interaction_log.get(round_name, {}).items():
            out_map = turn_payload.get(f"Turn {turn_name.split()[-1]}", None)
            # 구조 호환성을 위해 접근만 하고 실제 사용은 하지 않음
            
        # 기존 구조에 맞춰 다시 접근
        for turn_name, turn_payload in interaction_log.get(round_name, {}).items():
            out_map = turn_payload.get(f"Agent {i}", {}) # 현재 Agent i의 발언 기록 가져오기
            if out_map:
                for j in range(1, num_agents+1): # 대상 에이전트 1~n 순회
                    msg = out_map.get(f"Agent {j}") # Agent i -> Agent j 발언 가져오기
                    if msg: # 발언이 존재하면 buf에 추가
                        buf.append(str(msg))
        if buf: # 발언이 존재하면
            utterances.append({ # 에이전트 발언 기록으로 정리
                "agent_index": i,
                "agent_role": medical_agents[i-1].role,
                "text": "\n".join(buf).strip()
            })
            
    return utterances # 전체 라운드에서 수집된 발언 리스트 반환

def make_cocoa_prompt(question: str, round_index: int, utterances: List[Dict[str, Any]], top_k: int = 3) -> str:
    """
    COCOA 셀렉터에게 줄 프롬프트 구성: 제거되면 정답 수렴 가능성이 줄어드는 발언 상위 K개.
    """
    
    lines = [] # 발언들을 포맷하여 담을 리스트
    for u in utterances: # 모든 발언 순회
        lines.append(f"[Agent {u['agent_index']} | {u['agent_role']}] {u['text']}")
        # 각 발언을 "에이전트 번호 | 역할: 발언 내용" 형식으로 변환
        
    joined = "\n".join(lines) if lines else "(no utterances)"
    # 발언 있으면 줄바꿈으로 합치고, 없으면 "(no utterances)" 표시
    
    return ( # LLM에 줄 프롬프트 생성
        "You are an expert evaluator. Consider the following group discussion utterances.\n"
        "Task: Pick the top {K} utterances whose removal would most reduce the probability of reaching the correct final diagnosis/answer.\n"
        "Return STRICT JSON only, no prose. Schema:\n"
        "{\"top_k\": [{\"agent_index\": int, \"agent_role\": str, \"reason\": str, \"score\": float}], \"notes\": str}\n"
        "Constraints:\n"
        "- score in [0,1], higher means more crucial.\n"
        "- Keep top_k length <= {K}.\n\n"
        f"Question: {question}\n"
        f"Round: {round_index}\n\n"
        f"Utterances:\n{joined}\n"
    ).replace("{K}", str(top_k))
    # {K} 부분을 실제 top_k 값으로 대체하여 최종 문자열 반환

def parse_cocoa_result(cocoa_text: str,
                       utterances: List[Dict[str, Any]],
                       top_k: int = 3) -> List[Dict[str, Any]]:
    """
    COCOA 결과(JSON)를 파싱. 실패하면 폴백으로 '길이 상위 K개' 발언을 선택.
    - 반환: [{agent_index, agent_role, score, reason}, ...]
    """
    
    blob = _extract_json_block(cocoa_text or "") # 응답에서 json 블록만 추출
    data, err = _safe_json_loads(blob) # 안전하게 json 파싱 시도
    if not data or "top_k" not in data: # 파싱 실패하거나 top_k 키 없음
        # 폴백: 텍스트 길이 기준 상위 K
        fallback = sorted(utterances, key=lambda x: len(x["text"]), reverse=True)[:top_k]
        return [ # 길이가 긴 발언 K개를 강제로 중요 발언으로 선택
            {
                "agent_index": u["agent_index"], # 에이전트 번호 
                "agent_role": u["agent_role"], # 에이전트 역할
                "score": 1.0, # 점수 1.0 고정
                "reason": "fallback:longest-utterance" # 이유: 폴백임을 명시
            } for u in fallback
        ]
        
    top = [] # 파싱 성공 시 여기서 결과 정리
    for item in (data.get("top_k") or [])[:top_k]: # json 안에서 top_k 항목 순회
        ai = int(item.get("agent_index", 0)) # 에이전트 번호
        role = item.get("agent_role") or next((u["agent_role"] for u in utterances if u["agent_index"] == ai), None)
        # json에 role이 없으면 utterances에서 찾기
        score = float(item.get("score", 1.0)) # 점수 (없으면 1.0)
        top.append({ # 결과 리스트에 추가
            "agent_index": ai,
            "agent_role": role,
            "score": score,
            "reason": item.get("reason", "") # 이유 (없으면 빈 문자열)
        })
    return top # 최종 Top-K 리스트 반환

def summarize_round_scores(cocoa_round_data, num_agents):
    round_scores = {idx: 0.0 for idx in range(1, num_agents+1)}
    for item in cocoa_round_data:
        ai = int(item["agent_index"])
        sc = float(item["score"])
        round_scores[ai] += sc
    return round_scores
# ============================================================================ 

# 모델 초기화
def setup_model(model_name):
    # API key 설정 및 모델 클라이언트 반환
    if 'gemini' in model_name:  # 모델 이름에 gemini가 포함된 경우
        genai.configure(api_key=os.environ['genai_api_key'])  # gemini용 API 키 설정
        return genai, None  # gemini 클라이언트 반환
    elif 'gpt' in model_name:  # 모델 이름에 gpt가 포함된 경우
        client = OpenAI(api_key=os.environ['openai_api_key'])  # openai용 클라이언트 생성
        return None, client  # openai 클라이언트 반환
    else:
        raise ValueError(f"Unsupported model: {model_name}")  # 지원되지 않는 모델에 대해 예외 처리

# 데이터셋 로딩 함수 (read train/test jsonl)
def load_data(dataset):
    # 데이터셋 내 train/test 읽어 리스트로 반환
    test_qa = []  # 테스트용 질문 저장 리스트
    examplers = []  # 훈련 예시(예제) 저장 리스트

    test_path = f'../data/{dataset}/test.jsonl'  # 테스트 파일 경로 생성
    with open(test_path, 'r') as file:
        for line in file:
            test_qa.append(json.loads(line))  # 한 줄씩 JSON 파싱하여 추가

    train_path = f'../data/{dataset}/train.jsonl'  # 훈련 파일 경로 생성
    with open(train_path, 'r') as file:
        for line in file:
            examplers.append(json.loads(line))  # 한 줄씩 JSON 파싱하여 추가

    return test_qa, examplers  # 두 리스트 반환

# 문제 생성 함수 (보기 포함한 질문 생성)
def create_question(sample, dataset):
    # medqa 기준으로 보기 랜덤 셔플 후 질문 생성
    if dataset == 'medqa':
        question = sample['question'] + " Options: "  # 질문 시작
        options = []  # 보기 목록

        for k, v in sample['options'].items():
            options.append("({}) {}".format(k, v))  # 보기 형식 (A) Text
        
        random.shuffle(options)  # 보기 랜덤 섞기
        question += " ".join(options)  # 보기들을 하나의 문자열로 붙임
        return question, None  # 질문 반환 (정답 없음)
    
    return sample['question'], None  # 다른 데이터셋은 질문만 반환

# 난이도 판단 함수 (adaptive일 경우 LLM 판단 사용)
def determine_difficulty(question, difficulty):
    # basic, intermediate, advanced 중 하나로 반환
    if difficulty != 'adaptive':  # 사용자가 고정 난이도를 설정한 경우
        return difficulty
    
    # 난이도를 분류하기 위한 프롬프트 작성
    difficulty_prompt = f"""Now, given the medical query as below, you need to decide the difficulty/complexity of it:\n{question}.\n\nPlease indicate the difficulty/complexity of the medical query among below options:\n1) basic: a single medical agent can output an answer.\n2) intermediate: number of medical experts with different expertise should dicuss and make final decision.\n3) advanced: multiple teams of clinicians from different departments need to collaborate with each other to make final decision."""

    # 의료 전문가 역할을 하는 에이전트 생성
    medical_agent = Agent(instruction='You are a medical expert who conducts initial assessment and your job is to decide the difficulty/complexity of the medical query.', role='medical expert', model_info='gpt-3.5')
    medical_agent.chat('You are a medical expert who conducts initial assessment and your job is to decide the difficulty/complexity of the medical query.')  # 초기 시스템 프롬프트 전달
    response = medical_agent.chat(difficulty_prompt)  # 질문에 대해 응답 받기

    # 응답 내용 기반으로 난이도 분류
    if 'basic' in response.lower() or '1)' in response.lower():
        return 'basic'
    elif 'intermediate' in response.lower() or '2)' in response.lower():
        return 'intermediate'
    elif 'advanced' in response.lower() or '3)' in response.lower():
        return 'advanced'
    
    
def collect_metrics(start_time, api_calls, agent_count, opinion_exchanges):
    end_time = time.perf_counter()
    convergence_time_s = end_time - start_time
    
    return {
        "api_calls": api_calls,
        "convergence_time_s": convergence_time_s,
        "agent_count": agent_count,
        "opinion_exchanges": opinion_exchanges
    }
    

def process_basic_query(question, examplers, model, args):
    start_time = time.perf_counter()
    api_calls = 0
    agent_count = 1
    opinion_exchanges = 0  
    
    # 예시 질문 기반 reasoning 포함 후 응답 생성
    medical_agent = Agent(instruction='You are a helpful medical agent.', role='medical expert', model_info=model)
    new_examplers = [] # reasoning 포함된 새 예시 리스트 초기화
    
    if args.dataset == 'medqa': # medqa 데이터셋일 경우에만 예시 셔플 및 처리
        random.shuffle(examplers) # 예시를 무작위로 섞음
        for ie, exampler in enumerate(examplers[:5]): # 상위 5개 예시만 사용
            tmp_exampler = {}
            exampler_question = exampler['question'] # 예시 질문 텍스트 추출
            choices = [f"({k}) {v}" for k, v in exampler['options'].items()] # 보기 (A) text 형식으로 변환
            random.shuffle(choices) # 보기 순서도 섞음
            exampler_question += " " + ' '.join(choices) # 질문에 보기 붙이기
            exampler_answer = f"Answer: ({exampler['answer_idx']}) {exampler['answer']}\n\n" # 정답 형식 구성
            
            # 에이전트에게 질문과 정답을 주고, 모르는 상태라고 가정하고 이유 생성 요청
            exampler_reason = medical_agent.chat(
                f"You are a helpful medical agent. Below is an example of medical knowledge question and answer. After reviewing the below medical question and answering, can you provide 1-2 sentences of reason that support the answer as you didn't know the answer ahead?\n\nQuestion: {exampler_question}\n\nAnswer: {exampler_answer}"
                )
            api_calls += 1 # chat() 호출 시 카운트

            # 새 예시 포맷 구성
            tmp_exampler['question'] = exampler_question
            tmp_exampler['reason'] = exampler_reason
            tmp_exampler['answer'] = exampler_answer
            new_examplers.append(tmp_exampler) # 리스트에 추가
    
    # 최종 질의에 사용할 단일 에이전트 생성
    single_agent = Agent(
        instruction='You are a helpful assistant that answers multiple choice questions about medical knowledge.',
        role='medical expert',
        examplers=new_examplers,
        model_info=model
    )
    
    # 시스템 프롬프트로 역할 다시 설정
    single_agent.chat('You are a helpful assistant that answers multiple choice questions about medical knowledge.')
    api_calls += 1
    
    # 최종 질의 step-by-step 답변 생성
    final_decision = single_agent.temp_responses(
        f'''The following are multiple choice questions (with answers) about medical knowledge. Let's think step by step.\n\n**Question:** {question}\nAnswer: ''',
        img_path=None
    )
    api_calls += 1
    
    metrics = collect_metrics(start_time, api_calls, agent_count, opinion_exchanges)
    
    return {
        "final_decision": final_decision,
        "metrics": metrics
    }

# intermediate 난이도 질의 처리 (전문가 다수의 참여형 협의)
# 1단계: 전문가 모집 --> 2단계: 토론 --> 3단계: 최종 정답 결정
# 상호작용 기록 및 트리, 표 출력 포함
# 복수 agent 생성 및 hierarchy  구성 --> 의견 교환 시뮬레이션 --> moderator가 최종 결정
def process_intermediate_query(question, examplers, model, args):
    start_time = time.perf_counter()
    api_calls = 0
    opinion_exchanges = 0
    
    
    cprint("[INFO] Step 1. Expert Recruitment", 'yellow', attrs=['blink'])
    recruit_prompt = (
        "You are an experienced medical expert who recruits a group of experts with "
        "diverse identity and ask them to discuss and solve the given medical query. "
    )
    
    tmp_agent = Agent(instruction=recruit_prompt, role='recruiter', model_info='gpt-3.5')
    tmp_agent.chat(recruit_prompt)
    api_calls += 1
    
    num_agents = 5  # You can adjust this number as needed
    recruited = tmp_agent.chat(
        f"Question: {question}\nYou can recruit {num_agents} experts in different medical expertise."
        "Considering the medical question and the options for the answer, what kind of experts will you recruit to better make an accurate answer?\n"
        "Also, you need to specify the communication structure between experts (e.g., Pulmonologist == Neonatologist == Medical Geneticist == Pediatrician > Cardiologist), or indicate if they are independent.\n\n"
        "For example, if you want to recruit five experts, you answer can be like:\n"
        "1. Pediatrician - Specializes in the medical care of infants, children, and adolescents. - Hierarchy: Independent\n"
        "2. Cardiologist - Focuses on the diagnosis and treatment of heart and blood vessel-related conditions. - Hierarchy: Pediatrician > Cardiologist\n"
        "3. Pulmonologist - Specializes in the diagnosis and treatment of respiratory system disorders. - Hierarchy: Independent\n"
        "4. Neonatologist - Focuses on the care of newborn infants, especially those who are born prematurely or have medical issues at birth. - Hierarchy: Independent\n"
        "5. Medical Geneticist - Specializes in the study of genes and heredity. - Hierarchy: Independent\n\n"
        "Please answer in above format, and do not include your reason."
    )
    api_calls += 1

    agents_info = [agent_info.split(" - Hierarchy: ") for agent_info in recruited.split('\n') if agent_info]
    agents_data = [(info[0], info[1]) if len(info) > 1 else (info[0], None) for info in agents_info]

    agent_emoji = ['\U0001F468\u200D\u2695\uFE0F', '\U0001F468\U0001F3FB\u200D\u2695\uFE0F', '\U0001F469\U0001F3FC\u200D\u2695\uFE0F', '\U0001F469\U0001F3FB\u200D\u2695\uFE0F', '\U0001f9d1\u200D\u2695\uFE0F', '\U0001f9d1\U0001f3ff\u200D\u2695\uFE0F', '\U0001f468\U0001f3ff\u200D\u2695\uFE0F', '\U0001f468\U0001f3fd\u200D\u2695\uFE0F', '\U0001f9d1\U0001f3fd\u200D\u2695\uFE0F', '\U0001F468\U0001F3FD\u200D\u2695\uFE0F']
    random.shuffle(agent_emoji)

    hierarchy_agents = parse_hierarchy(agents_data, agent_emoji)

    agent_list = ""
    for i, agent in enumerate(agents_data):
        try:
            agent_role = agent[0].split('-')[0].split('.')[1].strip().lower()
            description = agent[0].split('-')[1].strip().lower()
            agent_list += f"Agent {i+1}: {agent_role} - {description}\n"
        except Exception as e:
            print(f"\n\n[WARN] skipped malformed agent line at index {i}: {agent} ({e})\n\n") # 형식이 안 맞으면 스킵, 디버깅용 로그
            continue

    agent_dict = {}
    medical_agents = []
    for agent in agents_data:
        try:
            agent_role = agent[0].split('-')[0].split('.')[1].strip().lower()
            description = agent[0].split('-')[1].strip().lower()
        except:
            continue
        
        inst_prompt = (
            f"You are a {agent_role} who {description}. "
            "Your job is to collaborate with other medical experts in a team."
        )
        _agent = Agent(instruction=inst_prompt, role=agent_role, model_info=model)
        _agent.chat(inst_prompt)
        api_calls += 1
        
        agent_dict[agent_role] = _agent
        medical_agents.append(_agent)

    for idx, agent in enumerate(agents_data):
        try:
            print(f"Agent {idx+1} ({agent_emoji[idx]} {agent[0].split('-')[0].strip()}): {agent[0].split('-')[1].strip()}")
        except:
            print(f"Agent {idx+1} ({agent_emoji[idx]}): {agent[0]}")

    fewshot_examplers = ""
    medical_agent = Agent(instruction='You are a helpful medical agent.', role='medical expert', model_info=model)
    if args.dataset == 'medqa':
        random.shuffle(examplers)
        for ie, exampler in enumerate(examplers[:5]):
            exampler_question = f"[Example {ie+1}]\n" + exampler['question']
            options = [f"({k}) {v}" for k, v in exampler['options'].items()]
            random.shuffle(options)
            exampler_question += " " + " ".join(options)
            exampler_answer = f"Answer: ({exampler['answer_idx']}) {exampler['answer']}"
            exampler_reason = tmp_agent.chat(
                "Below is an example of medical knowledge question and answer. After reviewing the below medical question and answering, "
                "can you provide 1-2 sentences of reason that support the answer as you didn't know the answer ahead?\n\n"
                f"Question: {exampler_question}\n\nAnswer: {exampler_answer}"
            )
            api_calls += 1
            
            exampler_question += f"\n{exampler_answer}\n{exampler_reason}\n\n"
            fewshot_examplers += exampler_question

    print()
    cprint("[INFO] Step 2. Collaborative Decision Making", 'yellow', attrs=['blink'])
    cprint("[INFO] Step 2.1. Hierarchy Selection", 'yellow', attrs=['blink'])
    print_tree(hierarchy_agents[0], horizontal=False)
    print()

    num_rounds = 5
    num_turns = 5
    num_agents = len(medical_agents)
    agent_count = len(medical_agents)

    interaction_log = {
        f'Round {round_num}': {
            f'Turn {turn_num}': {
                f'Agent {source_agent_num}': {
                    f'Agent {target_agent_num}': None
                    for target_agent_num in range(1, num_agents + 1)
                    }
                for source_agent_num in range(1, num_agents + 1)
            } for turn_num in range(1, num_turns + 1)
        } for round_num in range(1, num_rounds + 1)
    }

    cprint("[INFO] Step 2.2. Participatory Debate", 'yellow', attrs=['blink'])

    round_opinions = {n: {} for n in range(1, num_rounds+1)}
    round_answers = {n: None for n in range(1, num_rounds+1)}
    initial_report = ""
    for k, v in agent_dict.items():
        opinion = v.chat(
            f"Given the examplers, please return your answer to the medical query among the -option provided.\n\n{fewshot_examplers}\n\n"
            f"Question: {question}\n\nYour answer should be like below format.\n\nAnswer: "
        )
        api_calls += 1
        
        initial_report += f"({k.lower()}): {opinion}\n"
        round_opinions[1][k.lower()] = opinion

    final_answer = None
    
    total_cocoa_scores = {i+1: 0.0 for i in range(num_agents)} # agent_index 누적 점수
    round_top_utterances = {} # "Round n" 선정 항목들
    
    for n in range(1, num_rounds+1):
        print(f"== Round {n} ==")
        round_name = f"Round {n}"
        round_summarizer = Agent(
            instruction="You are a medical assistant who excels at summarizing and synthesizing based on multiple experts from various domain experts.",
            role="medical assistant",
            model_info=model
        )
        round_summarizer.chat(
            "You are a medical assistant who excels at summarizing and synthesizing based on multiple experts from various domain experts."
        )
        api_calls += 1
        
        assessment = "".join(f"({k.lower()}): {v}\n" for k, v in round_opinions[n].items())

        report = round_summarizer.chat(
            "Here are some reports from different medical domain experts.\n\n"
            f"{assessment}\n\n"
            "You need to complete the following steps\n"
            "1. Take careful and comprehensive consideration of the following reports.\n"
            "2. Extract key knowledge from the following reports.\n"
            "3. Derive the comprehensive and summarized analysis based on the knowledge\n"
            "4. Your ultimate goal is to derive a refined and synthesized report based on the following reports.\n\n"
            "You should output in exactly the same format as: Key Knowledge:; Total Analysis:"
        )
        api_calls += 1
        
        num_yes = 0
        for turn_num in range(num_turns):
            num_yes = 0
            turn_name = f"Turn {turn_num + 1}"
            print(f"|_{turn_name}")

            for idx, v in enumerate(medical_agents):
                all_comments = "".join(
                    f"{_k} -> Agent {idx+1}: {_v[f'Agent {idx+1}']}\n"
                    for _k, _v in interaction_log[round_name][turn_name].items()
                )
                
                participation_decision = v.chat(
                    "Given the opinions from other medical experts in your team, please indicate whether you want to talk to any expert (yes/no)\n\n"
                    "Opinions:\n{}".format(assessment if n == 1 else all_comments)
                )
                api_calls += 1
                
                if 'yes' in participation_decision.lower().strip():                
                    chosen_expert = v.chat(
                        "Enter the number of the expert you want to talk to:\n"
                        f"{agent_list}\n"
                        "For example, if you want to talk with Agent 1. Pediatrician, return just 1. "
                        "If you want to talk with more than one expert, please return 1,2 and don't return the reasons."
                    )
                    api_calls += 1
                    
                    chosen_experts = [int(ce) for ce in chosen_expert.replace('.', ',').split(',') if ce.strip().isdigit()]

                    for ce in chosen_experts:
                        specific_question = v.chat(
                            f"Please remind your medical expertise and then leave your opinion to an expert you chose (Agent {ce}. {medical_agents[ce-1].role}). "
                            "You should deliver your opinion once you are confident enough and in a way to convince other expert with a short reason."
                        )
                        api_calls += 1
                        
                        print(f" Agent {idx+1} ({agent_emoji[idx]} {medical_agents[idx].role}) -> Agent {ce} ({agent_emoji[ce-1]} {medical_agents[ce-1].role}) : {specific_question}")
                        interaction_log[round_name][turn_name][f'Agent {idx+1}'][f'Agent {ce}'] = specific_question
                        num_yes += 1
                else:
                    print(f" Agent {idx+1} ({agent_emoji[idx]} {v.role}): \U0001f910")
                    
            if num_yes == 0:
                break
        
            # === COCOA: 이 라운드에서 중요 발언 상위 K 추출 ===
            utterances = collect_round_utterances(interaction_log, round_name, medical_agents) # 현재 라운드의 각 에이전트 발언을 모아 리스트로 저장
            if utterances:  # 아무 발언도 없으면 스킵
                cocoa_selector = Agent( # COCOA 평가를 수행할 에이전트 인스턴스 생성
                    instruction="You are a rigorous evaluator who identifies crucial utterances.",
                    role="cocoa-evaluator", # 내부 표기용 역할 이름
                    model_info=model
                )
                
                cocoa_prompt = make_cocoa_prompt(question, n, utterances, top_k=3) # 질문, 라운드 인덱스, 발언 목록을 넣어 COCOA용 프롬프트 생성
                cocoa_raw = cocoa_selector.chat(cocoa_prompt) # LLM에 프롬프트를 보내어 중요 발언 Top-K json 결과 수신
                api_calls += 1 # LLM 호출 횟수 카운트 +1

                cocoa_top = parse_cocoa_result(cocoa_raw, utterances, top_k=3) # 원시 응답에서 json을 안전하게 파싱(실패 시 폶백)하여 Top-K 리스트 생성
                if round_name not in round_top_utterances:
                    round_top_utterances[round_name] = []
                round_top_utterances[round_name].extend(cocoa_top)

                # 점수 누적(라운드별 중요 발언자 보상)
                for item in cocoa_top: # COCOA가 뽑은 각 항목에 대해
                    idx = int(item.get("agent_index", 0)) # 에이전트 인덱스(1-based)를 정수로 취득
                    sc = float(item.get("score", 1.0)) # 중요도 점수(0~1)를 실수로 취득
                    if idx in total_cocoa_scores: # 누적 점수 딕셔너리에 키가 존재할 시
                        total_cocoa_scores[idx] += sc # 해당 에이전트의 누적 점수에 가산

                print(f"[COCOA] {round_name} top picks:", cocoa_top) # 현재 라운드에서 선정된 중요 발언 Top-K를 콘솔에 출력            
        
        # 라운드별 점수 합계 저장
        round_items = round_top_utterances.get(round_name, [])
        round_scores = summarize_round_scores(round_items, num_agents)
        metrics.setdefault("round_cocoa_scores", {})[round_name] = round_scores
        
        ranked = sorted(round_scores.items(), key=lambda x: x[1], reverse=True)
        top3 = [{
                "agent_index": idx,
                "agent_role": medical_agents[idx-1].role,
                "score": score}
            for idx, score in ranked[:3]
        ]
        metrics.setdefault("round_top3_agents", {})[round_name] = top3

        round_final_answers = {}
        for i, agent in enumerate(medical_agents):
            response = agent.chat(
                "Now that you've interacted with other medical experts, remind your expertise and the comments from other experts and make your final answer to the given question:\n"
                f"{question}\nAnswer: "
            )
            api_calls += 1
            round_final_answers[agent.role] = response

        round_answers[round_name] = round_final_answers
        final_answer = round_final_answers

    print('\nInteraction Log')
    myTable = PrettyTable([''] + [f"Agent {i+1} ({agent_emoji[i]})" for i in range(len(medical_agents))])

    for i in range(1, len(medical_agents)+1):
        row = [f"Agent {i} ({agent_emoji[i-1]})"]
        for j in range(1, len(medical_agents)+1):
            if i == j:
                row.append('')
            else:
                i2j = any(interaction_log[f'Round {k}'][f'Turn {l}'][f'Agent {i}'][f'Agent {j}'] is not None
                          for k in range(1, len(interaction_log)+1)
                          for l in range(1, len(interaction_log['Round 1'])+1))
                j2i = any(interaction_log[f'Round {k}'][f'Turn {l}'][f'Agent {j}'][f'Agent {i}'] is not None
                          for k in range(1, len(interaction_log)+1)
                          for l in range(1, len(interaction_log['Round 1'])+1))
                
                if not i2j and not j2i:
                    row.append(' ')
                elif i2j and not j2i:
                    row.append(f'\u270B ({i}->{j})')
                elif j2i and not i2j:
                    row.append(f'\u270B ({i}<-{j})')
                elif i2j and j2i:
                    row.append(f'\u270B ({i}<->{j})')

        myTable.add_row(row)
        if i != len(medical_agents):
            myTable.add_row(['' for _ in range(len(medical_agents)+1)])
    
    print(myTable)

    cprint("\n[INFO] Step 3. Final Decision", 'yellow', attrs=['blink'])
    
    moderator = Agent(
        "You are a final medical decision maker who reviews all opinions from different medical experts and make final decision.", 
        "Moderator", 
        model_info=model
    )
    moderator.chat(
        "You are a final medical decision maker who reviews all opinions from different medical experts and make final decision."
    )
    api_calls += 1
    
    _decision = moderator.temp_responses(
        "Given each agent's final answer, please review each agent's opinion and make the final answer to the question by taking majority vote. "
        "Your answer should be like below format:\nAnswer: C) 2th pharyngeal arch\n"
        f"{final_answer}\n\nQuestion: {question}", 
        img_path=None
    )
    api_calls += 1
    final_decision = {'majority': _decision}

    emoji = "\U0001F468\u200D\u2696\uFE0F"
    print(f"{emoji} moderator's final decision (by majority vote):", _decision)
    print()

    for r in range(1, num_rounds+1):
        for t in range(1, num_turns+1):
            for i in range(1, num_agents+1):
                for j in range(1, num_agents+1):
                    if i == j:
                        continue
                    if interaction_log[f'Round {r}'][f'Turn {t}'][f'Agent {i}'][f'Agent {j}'] is not None:
                        opinion_exchanges += 1
                        
    metrics = collect_metrics(start_time, api_calls, agent_count, opinion_exchanges)
    metrics.update({
        "total_cocoa_scores": total_cocoa_scores,
        "round_top_utterances": round_top_utterances,
    })
    
    return {
        "final_decision": final_decision,
        "metrics": metrics
    }

# advanced 난이도 질의 처리 (여러 팀이 협업 --> 종합 보고)
# 팀 구성 --> 초기 평가 --> 개별 팀 판단 --> 최종 종합 평가
# 각 팀 별 리더 주도 하에 의견 생성 및 종합 --> 최종 결정 도출
def process_advanced_query(question, model, args):
    start_time = time.perf_counter()
    api_calls = 0
    opinion_exchanges = 0
    
    print("[STEP 1] Recruitment")
    group_instances = []

    recruit_prompt = (
        "You are an experienced medical expert. Given the complex medical query, "
        "you need to organize Multidisciplinary Teams (MDTs) and the members in MDT "
        "to make accurate and robust answer."
    )

    tmp_agent = Agent(instruction=recruit_prompt, role='recruiter', model_info='gpt-4o-mini')
    tmp_agent.chat(recruit_prompt)
    api_calls += 1

    num_teams = 3  # You can adjust this number as needed
    num_agents = 3  # You can adjust this number as needed

    recruited = tmp_agent.chat(f"Question: {question}\n\nYou should organize {num_teams} MDTs with different specialties or purposes and each MDT should have {num_agents} clinicians. Considering the medical question and the options, please return your recruitment plan to better make an accurate answer.\n\nImportant: Return the output strictly in plain text.\nDo NOT use Markdown, bold, bullet points, or extra symbols.\nFollow exactly this format:\n\nGroup X - <Team Name>\nMember 1: <Role> - <Expertise>\nMember 2: <Role> - <Expertise>\nMember 3: <Role> - <Expertise>\n\nFor example, the following can an example answer:\nGroup 1 - Initial Assessment Team (IAT)\nMember 1: Otolaryngologist (ENT Surgeon) (Lead) - Specializes in ear, nose, and throat surgery, including thyroidectomy. This member leads the group due to their critical role in the surgical intervention and managing any surgical complications, such as nerve damage.\nMember 2: General Surgeon - Provides additional surgical expertise and supports in the overall management of thyroid surgery complications.\nMember 3: Anesthesiologist - Focuses on perioperative care, pain management, and assessing any complications from anesthesia that may impact voice and airway function.\n\nGroup 2 - Diagnostic Evidence Team (DET)\nMember 1: Endocrinologist (Lead) - Oversees the long-term management of Graves' disease, including hormonal therapy and monitoring for any related complications post-surgery.\nMember 2: Speech-Language Pathologist - Specializes in voice and swallowing disorders, providing rehabilitation services to improve the patient's speech and voice quality following nerve damage.\nMember 3: Neurologist - Assesses and advises on nerve damage and potential recovery strategies, contributing neurological expertise to the patient's care.\n\nGroup 3 - Patient History Team (PHT)\nMember 1: Psychiatrist or Psychologist (Lead) - Addresses any psychological impacts of the chronic disease and its treatments, including issues related to voice changes, self-esteem, and coping strategies.\nMember 2: Physical Therapist - Offers exercises and strategies to maintain physical health and potentially support vocal function recovery indirectly through overall well-being.\nMember 3: Vocational Therapist - Assists the patient in adapting to changes in voice, especially if their profession relies heavily on vocal communication, helping them find strategies to maintain their occupational roles.\n\nGroup 4 - Final Review and Decision Team (FRDT)\nMember 1: Senior Consultant from each specialty (Lead) - Provides overarching expertise and guidance in decision\nMember 2: Clinical Decision Specialist - Coordinates the different recommendations from the various teams and formulates a comprehensive treatment plan.\nMember 3: Advanced Diagnostic Support - Utilizes advanced diagnostic tools and techniques to confirm the exact extent and cause of nerve damage, aiding in the final decision.\n\nAbove is just an example, thus, you should organize your own unique MDTs but you should include Initial Assessment Team (IAT) and Final Review and Decision Team (FRDT) in your recruitment plan. When you return your answer, please strictly refer to the above format.")
    api_calls += 1
    
    groups = [group.strip() for group in recruited.split("Group") if group.strip()]
    group_strings = ["Group " + group for group in groups]
    
    for i1, gs in enumerate(group_strings):
        res_gs = parse_group_info(gs)
        print(f"Group {i1+1} - {res_gs['group_goal']}")
        for i2, member in enumerate(res_gs['members']):
            print(f" Member {i2+1} ({member['role']}): {member['expertise_description']}")
        print()

        group_instance = Group(res_gs['group_goal'], res_gs['members'], question)
        if getattr(group_instance, "members", []):
            group_instances.append(group_instance)
            print(f"[DEBUG] Created group instance: goal={group_instance.goal}, members={len(group_instance.members)}")
        else:
            print(f"[SKIP] '{res_gs['group_goal']}' skipped: no members recruited.") # 그룹 생성 직후 멤버거 0명인 그룹은 미등록 처리.

    # STEP 2. initial assessment from each group
    # STEP 2.1. IAP Process
    initial_assessments = []

    for group_instance in group_instances:
        if 'initial' in group_instance.goal.lower() or 'iap' in group_instance.goal.lower():
            try:
                init_assessment = group_instance.interact(comm_type='internal')
                api_calls += 1; opinion_exchanges += 1
                initial_assessments.append([group_instance.goal, init_assessment])
            except Exception as e:
                print(f"[SKIP] IAT group '{group_instance.goal}' skipped: {e}")
                
    initial_assessment_report = ""
    for idx, init_assess in enumerate(initial_assessments):
        initial_assessment_report += f"Group {idx+1} - {init_assess[0]}\n{init_assess[1]}\n\n"

    # STEP 2.2. other MDTs Process
    assessments = []
    for group_instance in group_instances:
        if 'initial' not in group_instance.goal.lower() and 'iap' not in group_instance.goal.lower():
            try:
                assessment = group_instance.interact(comm_type='internal')
                api_calls += 1; opinion_exchanges += 1
                assessments.append([group_instance.goal, assessment])
            except Exception as e:
                print(f"[SKIP] IAT group '{group_instance.goal}' skipped: {e}")
                
    
    assessment_report = ""
    for idx, assess in enumerate(assessments):
        assessment_report += f"Group {idx+1} - {assess[0]}\n{assess[1]}\n\n"
    
    # STEP 2.3. FRDT Process
    final_decisions = []
    for group_instance in group_instances:
        if 'review' in group_instance.goal.lower() or 'decision' in group_instance.goal.lower() or 'frdt' in group_instance.goal.lower():
            try:
                decision = group_instance.interact(comm_type='internal')
                api_calls += 1; opinion_exchanges += 1
                final_decisions.append([group_instance.goal, decision])
            except Exception as e:
                print(f"[SKIP] IAT group '{group_instance.goal}' skipped: {e}")
    
    compiled_report = ""
    for idx, decision in enumerate(final_decisions):
        compiled_report += f"Group {idx+1} - {decision[0]}\n{decision[1]}\n\n"
        
    if not initial_assessments and not assessments and not final_decisions:
        print("[SKIP] No valid group outputs; skipping this case.")
        return None
    
    # STEP 3. Final Decision
    decision_prompt = (
        "You are an experienced medical expert. Now, given the investigations from multidisciplinary teams (MDT), "
        "please review them very carefully and return your final decision to the medical query."
    )
    tmp_agent = Agent(instruction=decision_prompt, role='decision maker', model_info=model)
    tmp_agent.chat(decision_prompt)
    api_calls += 1

    final_decision = tmp_agent.temp_responses(
        f"Investigation:\n{initial_assessment_report}\n\nQuestion: {question}", img_path=None
    )
    api_calls += 1
    
    agent_count = sum(len(g.members) for g in group_instances)
    metrics = collect_metrics(start_time, api_calls, agent_count, opinion_exchanges)

    return {
        "final_decision": final_decision,
        "metrics": metrics
    }