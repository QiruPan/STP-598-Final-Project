import json
from openai import OpenAI
import time

client = OpenAI()

MODEL = "gpt-4.1-mini"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_cwe_map(cwec_data):
    """
    建立
    CWE-ID -> Extended_Description
    """
    mapping = {}

    weaknesses = cwec_data["Weakness_Catalog"]["Weaknesses"]["Weakness"]

    for w in weaknesses:
        cwe_id = str(w["@ID"])
        ext_desc = ""

        if "Extended_Description" in w:
            if isinstance(w["Extended_Description"], dict):
                ext_desc = w["Extended_Description"].get("#text", "")
            else:
                ext_desc = w["Extended_Description"]

        mapping[cwe_id] = ext_desc

    return mapping


def classify_poc(poc):
    """
    调 GPT 获取 CWE + description
    """

    prompt = f"""
You are a cybersecurity expert.

Given a vulnerability proof-of-concept record,
identify the most likely CWE type.

Return JSON only:

{{
"CWE": "CWE-XXX",
"description": "short description under 30 words"
}}

POC record:
{json.dumps(poc)}
"""

    response = client.responses.create(
        model=MODEL,
        input=prompt
    )

    text = response.output_text

    try:
        result = json.loads(text)
    except:
        result = {
            "CWE": "Unknown",
            "description": ""
        }

    return result


def main():

    poc_data = load_json("index_poc_cleaned.json")
    cwec_data = load_json("cwec.json")

    cwe_map = build_cwe_map(cwec_data)

    results = []

    for i, poc in enumerate(poc_data):

        print(f"Processing {i+1}/{len(poc_data)}")

        gpt_result = classify_poc(poc)

        cwe = gpt_result.get("CWE", "Unknown")

        cwe_id = cwe.replace("CWE-", "")

        extended_desc = cwe_map.get(cwe_id, "")

        item = {
            "id": poc["id"],
            "CWE": cwe,
            "description": gpt_result.get("description", ""),
            "Extended_Description": extended_desc
        }

        results.append(item)

        time.sleep(0.5)

    with open("poc_cwe_final.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("Done. Output saved to poc_cwe_final.json")


if __name__ == "__main__":
    main()