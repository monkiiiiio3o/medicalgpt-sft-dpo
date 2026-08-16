# -*- coding: utf-8 -*-
"""
从医疗 SFT 数据生成 MiniMind LoRA 训练集 (dataset/lora_medical.jsonl)

在服务器上跑（本地太慢）:
  export HF_ENDPOINT=https://hf-mirror.com   # 国内加速
  python scripts/make_lora_data.py --input /path/to/medical_sft.json --n 800
  python scripts/make_lora_data.py --input_hf shibing624/medical --n 800

支持两种输入格式（自动识别）:
  MedicalGPT/ShareGPT: {"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}]}
  MiniMind:           {"conversations":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}

输出格式（MiniMind SFT / LoRA 用）:
  {"conversations":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
"""
import argparse
import json
import os
import random
from itertools import islice

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
KEEP_ROLES = {"user", "assistant", "system"}


def normalize_conv(conv):
    """把 from/value 或 role/content 统一成 role/content"""
    out = []
    for m in conv:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from")
        content = m.get("content") or m.get("value")
        role = ROLE_MAP.get(role, role)
        if role in KEEP_ROLES and content:
            out.append({"role": role, "content": str(content).strip()})
    return out


def to_conversation(row):
    """从一行数据构建 [user, assistant] 对话，兼容两种格式：
    1) ShareGPT: {"conversations":[{from/value 或 role/content}, ...]}
    2) Alpaca:   {"instruction":..., "input":..., "output":...}
    """
    if row.get("conversations"):
        return normalize_conv(row["conversations"])
    instruction = (row.get("instruction") or "").strip()
    inp = (row.get("input") or "").strip()
    output = (row.get("output") or "").strip()
    if instruction and output:
        user = instruction if not inp else f"{instruction}\n\n{inp}"
        return [{"role": "user", "content": user},
                {"role": "assistant", "content": output}]
    return []


def read_json_any(path):
    """读 .json / .jsonl，兼容「整文件 JSON 数组」和「每行一个 JSON」"""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    # 先试整文件当 JSON 数组
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
    except Exception:
        pass
    # 再按行读 JSONL
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def iter_rows(path=None, hf_id=None, hf_config=None, hf_split="train"):
    """统一数据源迭代器：本地文件 或 HuggingFace streaming"""
    if path:
        return iter(read_json_any(path))
    if hf_id:
        from datasets import load_dataset
        try:
            if hf_config:
                ds = load_dataset(hf_id, hf_config, split=hf_split, streaming=True, trust_remote_code=True)
            else:
                ds = load_dataset(hf_id, split=hf_split, streaming=True, trust_remote_code=True)
        except Exception as e:
            raise SystemExit(
                f"加载 HF 数据集失败: {e}\n"
                f"提示: ① 检查是否已 export HF_ENDPOINT=https://hf-mirror.com；"
                f"② 若该数据集有多个 config，用 --hf_config 指定（如 shibing624/medical 的 finetune 部分）；"
                f"③ 或直接下载具体 json 文件后改用 --input 传入。"
            )
        return ds
    raise SystemExit("必须指定 --input 或 --input_hf 之一")


def main():
    parser = argparse.ArgumentParser(description="生成 MiniMind LoRA 医疗 SFT 数据")
    parser.add_argument("--input", type=str, default="", help="本地 json/jsonl 文件路径")
    parser.add_argument("--input_hf", type=str, default="", help="HuggingFace 数据集 id（如 shibing624/medical）")
    parser.add_argument("--hf_config", type=str, default="", help="HF 数据集 config（可选）")
    parser.add_argument("--hf_split", type=str, default="train", help="HF 数据集 split")
    parser.add_argument("--n", type=int, default=800, help="采样条数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset", "lora_medical.jsonl"),
                        help="输出路径")
    parser.add_argument("--min_len", type=int, default=20, help="assistant 回答的最小长度（过滤过短的）")
    args = parser.parse_args()

    random.seed(args.seed)
    rows = iter_rows(args.input or None, args.input_hf or None, args.hf_config or None, args.hf_split)

    kept, seen = [], set()
    for row in rows:
        conv = to_conversation(row)
        if len(conv) < 2:
            continue
        # 要求至少有一问一答，且答案是最后一条 assistant 且够长
        if conv[-1]["role"] != "assistant":
            continue
        if len(conv[-1]["content"]) < args.min_len:
            continue
        # 去重（按 user 问题）
        question = next((m["content"] for m in conv if m["role"] == "user"), "")
        if question in seen:
            continue
        seen.add(question)
        kept.append({"conversations": conv})
        if len(kept) >= args.n:
            break

    random.shuffle(kept)
    with open(args.output, "w", encoding="utf-8") as f:
        for item in kept:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"✅ 已生成 {len(kept)} 条 LoRA 数据 -> {args.output}")
    if kept:
        print("示例:")
        print(json.dumps(kept[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
