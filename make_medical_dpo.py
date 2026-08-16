# -*- coding: utf-8 -*-
"""
把 shibing624/medical 的 reward 数据转成 MedicalGPT DPO 格式

输入: {"question": "...", "response_chosen": "医生答复", "response_rejected": "本草答复"}
输出: {"conversations": [{"from": "human", "value": "..."}], "chosen": "...", "rejected": "..."}

用法（服务器上）:
  python make_medical_dpo.py --input medical_reward/train.json --output medical_reward/dpo_medical.jsonl --max_samples 1000
"""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--max_samples", type=int, default=0, help="0=全部")
    args = parser.parse_args()

    count = 0
    with open(args.input, "r", encoding="utf-8") as f_in, \
         open(args.output, "w", encoding="utf-8") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            question = (obj.get("question") or "").strip()
            chosen = (obj.get("response_chosen") or "").strip()
            rejected = (obj.get("response_rejected") or "").strip()
            if not (question and chosen and rejected):
                continue
            new_obj = {
                "conversations": [{"from": "human", "value": question}],
                "chosen": chosen,
                "rejected": rejected,
            }
            f_out.write(json.dumps(new_obj, ensure_ascii=False) + "\n")
            count += 1
            if args.max_samples and count >= args.max_samples:
                break
    print(f"✅ 转换完成：{count} 条 -> {args.output}")


if __name__ == "__main__":
    main()
