# -*- coding: utf-8 -*-
"""
从 Columbia-NLP/DPO-PKU-SafeRLHF 生成 MiniMind DPO 数据 (dataset/dpo.jsonl)

用法（服务器上跑）:
  export HF_ENDPOINT=https://hf-mirror.com
  python scripts/make_dpo_saferlhf.py --n 500
"""
import argparse
import json
import os
import random

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}


def norm_conv(conv):
    out = []
    for m in conv:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from")
        content = m.get("content") or m.get("value")
        role = ROLE_MAP.get(role, role)
        if role in ("user", "assistant", "system") and content:
            out.append({"role": role, "content": str(content).strip()})
    return out


def build_pair(row):
    """从一行数据构建 {chosen, rejected} 对话列表，字段名做容错"""
    prompt = (row.get("prompt") or row.get("question") or row.get("query")
              or row.get("instruction") or row.get("user"))
    chosen = (row.get("chosen") or row.get("chosen_response")
              or row.get("response_chosen") or row.get("chosen_answer"))
    rejected = (row.get("rejected") or row.get("rejected_response")
                or row.get("response_rejected") or row.get("rejected_answer"))
    if not (prompt and chosen and rejected):
        return None

    # prompt 可能是字符串，也可能是对话列表
    if isinstance(prompt, list):
        base = norm_conv(prompt)
    else:
        base = [{"role": "user", "content": str(prompt).strip()}]

    def mk(ans):
        if isinstance(ans, list):
            return norm_conv(ans)
        return base + [{"role": "assistant", "content": str(ans).strip()}]

    return {"chosen": mk(chosen), "rejected": mk(rejected)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_len", type=int, default=20)
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "dpo.jsonl"))
    args = parser.parse_args()

    from datasets import load_dataset
    ds = load_dataset("Columbia-NLP/DPO-PKU-SafeRLHF", split="train", streaming=True)
    it = iter(ds)

    # 先打印第一条的字段名，方便核对格式
    first = next(it)
    print("KEYS:", list(first.keys()))

    random.seed(args.seed)
    kept, seen = [], set()

    def process(r):
        pair = build_pair(r)
        if not pair:
            return
        c, rj = pair["chosen"], pair["rejected"]
        if len(c) < 2 or len(rj) < 2:
            return
        if len(c[-1]["content"]) < args.min_len or len(rj[-1]["content"]) < args.min_len:
            return
        key = c[0]["content"][:50]
        if key in seen:
            return
        seen.add(key)
        kept.append(pair)

    process(first)
    for r in it:
        process(r)
        if len(kept) >= args.n:
            break

    random.shuffle(kept)
    with open(args.output, "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ 已生成 {len(kept)} 条 DPO 偏好对 -> {args.output}")
    if kept:
        print("示例:")
        print(json.dumps(kept[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
