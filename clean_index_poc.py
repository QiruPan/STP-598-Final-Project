import json

input_file = "index_poc.json"
output_file = "index_poc_cleaned.json"

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

cleaned = []

for item in data:
    new_item = dict(item)
    
    # 删除 poc_raw
    if "poc_raw" in new_item:
        del new_item["poc_raw"]
    
    cleaned.append(new_item)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(cleaned, f, indent=2, ensure_ascii=False)

print(f"Cleaned file saved to {output_file}")