import json, re, os, math
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1) 파일 경로: 사용자의 실제 경로로 고정
INPUT_PATH = Path("/home/seonghwan/MDAgents/MDAgents/output/gpt-4o_medqa_adaptive.json")
if not INPUT_PATH.exists():
    raise FileNotFoundError(f"gpt-4o_medqa_adaptive.json 파일을 찾을 수 없습니다. 경로를 확인하세요. ({INPUT_PATH})")

# 2) 예측 문자 추출(단순 패턴)
_PATTERNS = [
    r"(?i)\banswer\s*[:=]\s*([A-Z])\b",
    r"(?i)\bfinal\s*decision\s*[:=]\s*([A-Z])\b",
    r"\(([A-Z])\)",
    r"\b([A-Z])\)",
    r"^\s*([A-Z])\s*[-:]",
]
def extract_text_from_response(resp):
    if isinstance(resp, dict):
        if "majority" in resp and isinstance(resp["majority"], dict):
            v = resp["majority"].get("0.0")
            return v if isinstance(v, str) else ("" if v is None else str(v))
        if "0.0" in resp:
            v = resp.get("0.0")
            return v if isinstance(v, str) else ("" if v is None else str(v))
        return ""
    return resp if isinstance(resp, str) else ""

def extract_pred_letter(text, allowed_letters=None):
    text = text or ""
    for pat in _PATTERNS:
        m = re.search(pat, text)
        if m:
            letter = m.group(1).upper()
            if allowed_letters is None or letter in allowed_letters:
                return letter
    return None

# 3) 로드 & 난이도별 정확도 계산
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

rows = []
for it in data:
    label = it.get("label")
    if isinstance(label, int):  # 드물게 인덱스로 저장된 경우 방어
        label = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[label]
    pred_text = extract_text_from_response(it.get("response"))
    pred = extract_pred_letter(pred_text, allowed_letters=set(it.get("options", {}).keys()))
    rows.append({"difficulty": it.get("difficulty", "unknown"), "label": label, "pred": pred})

df = pd.DataFrame(rows)
eval_df = df[df["label"].notna() & df["pred"].notna()].copy()

# 난이도별: N, 정답 수, 정확도
grp = (eval_df.assign(correct=(eval_df["label"] == eval_df["pred"]))
              .groupby("difficulty")["correct"]
              .agg(["sum", "count", "mean"])
              .rename(columns={"sum":"correct", "count":"n", "mean":"acc"})
              .sort_values("acc", ascending=False))

# 윌슨 95% CI 계산 함수
def wilson(p, n, z=1.96):
    if n == 0:
        return (None, None)
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    margin = (z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

grp["acc_low"], grp["acc_high"] = zip(*[wilson(row.acc, row.n) for row in grp.itertuples()])

print("읽은 파일:", INPUT_PATH)
print("\n난이도별 정확도 요약")
print(grp.assign(acc=lambda x:(x["acc"]*100).round(2),
                 acc_low=lambda x:(x["acc_low"]*100).round(2),
                 acc_high=lambda x:(x["acc_high"]*100).round(2)))

# 4) 막대 그래프 (오차막대=95% CI)
order = grp.index
heights = grp.loc[order, "acc"].values
yerr_lower = (grp.loc[order, "acc"] - grp.loc[order, "acc_low"]).values
yerr_upper = (grp.loc[order, "acc_high"] - grp.loc[order, "acc"]).values
yerr = [yerr_lower, yerr_upper]

plt.figure(figsize=(6,4))
plt.bar(order, heights, yerr=yerr, capsize=4)
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.title("Accuracy by Difficulty (with 95% CI)")
plt.tight_layout()
plt.show()
