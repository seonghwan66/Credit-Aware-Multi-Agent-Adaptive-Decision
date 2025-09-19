import json

# 경로 설정
jsonl_path = "/home/seonghwan/MDAgents/MDAgents/data/medmcqa/test.jsonl"
json_path = "/home/seonghwan/MDAgents/MDAgents/data/medmcqa/test.json"

# jsonl → json (리스트로 묶기)
converted = []
with open(jsonl_path, "r", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line)
        options = {
            "A": entry.get("opa"),
            "B": entry.get("opb"),
            "C": entry.get("opc"),
            "D": entry.get("opd"),
        }
        new_entry = {
            "question": entry["question"],
            "options": options,
            "answer": ["A", "B", "C", "D"][entry["cop"] - 1] if "cop" in entry else None,
            "choice_type": entry.get("choice_type"),
            "subject_name": entry.get("subject_name"),
            "topic_name": entry.get("topic_name"),
            "id": entry.get("id"),
            "explanation": entry.get("exp"),
        }
        converted.append(new_entry)

# 저장
with open(json_path, "w", encoding="utf-8") as f_out:
    json.dump(converted, f_out, ensure_ascii=False, indent=2)
