import json

# jsonl → json 변환 함수
input_path = "/home/seonghwan/MDAgents/MDAgents/data/test.jsonl"
output_path = "/home/seonghwan/MDAgents/MDAgents/data/medmcqa.json"

with open(input_path, "r", encoding="utf-8") as f_in:
    data = [json.loads(line) for line in f_in]

with open(output_path, "w", encoding="utf-8") as f_out:
    json.dump(data, f_out, indent=2, ensure_ascii=False)

# 변환 완료 후 결과 확인용
len(data), data[0]
