import json, os, argparse

def load_any(path):
    # 支持两种常见格式：
    # 1) JSON array: [ {...}, {...} ]
    # 2) JSONL: 每行一个 {...}
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(2048).lstrip()
    if head.startswith("["):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert isinstance(data, list), "JSON 以 [ 开头但不是 list"
        return data, "json_array"
    else:
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data.append(json.loads(line))
        return data, "jsonl"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_shards", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    data, fmt = load_any(args.input)
    n = len(data)
    print(f"Loaded {n} samples from {args.input} (format={fmt})")

    # round-up 分片：idx % num_shards
    counts = [0]*args.num_shards
    outs = [open(os.path.join(args.out_dir, f"shard_{i:02d}.jsonl"), "w", encoding="utf-8")
            for i in range(args.num_shards)]

    for i, item in enumerate(data):
        sid = i % args.num_shards
        outs[sid].write(json.dumps(item, ensure_ascii=False) + "\n")
        counts[sid] += 1

    for f in outs:
        f.close()

    for i, c in enumerate(counts):
        print(f"shard_{i:02d}.jsonl: {c}")

if __name__ == "__main__":
    main()