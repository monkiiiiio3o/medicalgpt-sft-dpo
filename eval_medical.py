# -*- coding: utf-8 -*-
"""
MedicalGPT 评测脚本：固定 8 道医学题，评测不同训练阶段的模型（SFT/DPO/GRPO）

用法（服务器上，medicalgpt 环境）:
  python eval_medical.py --base_model ~/Qwen2.5-1.5B-Instruct --lora_model outputs-sft-qwen-v1  --output sft_eval.txt
  python eval_medical.py --base_model ~/Qwen2.5-1.5B-Instruct --lora_model outputs-dpo-qwen-v1  --output dpo_eval.txt
  python eval_medical.py --base_model ~/Qwen2.5-1.5B-Instruct --lora_model outputs-grpo-qwen-v1 --output grpo_eval.txt

关键：对比时解码参数（temperature/top_p/max_new_tokens）必须一致，唯一变量是训练阶段。
"""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 固定评测题（覆盖常见科室，与 MiniMind 的 eval 思路一致）
QUESTIONS = [
    "高血压患者饮食要注意什么？",
    "发烧38度需要吃药吗？",
    "糖尿病的典型症状有哪些？",
    "感冒和流感有什么区别？",
    "如何预防骨质疏松？",
    "抑郁症的主要表现有哪些？",
    "胃溃疡的常见原因和症状是什么？",
    "老年人如何预防心脑血管疾病？",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True, help="HF 格式基础模型目录")
    parser.add_argument("--base_lora", type=str, default="", help="底层 LoRA（如 SFT）目录，先加载")
    parser.add_argument("--lora_model", type=str, default="", help="上层 LoRA（如 DPO/ORPO）目录")
    parser.add_argument("--output", type=str, default="eval_result.txt", help="结果保存路径")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    from peft import PeftModel
    if args.base_lora:
        model = PeftModel.from_pretrained(model, args.base_lora)
    if args.lora_model:
        model = PeftModel.from_pretrained(model, args.lora_model)
    model.eval()

    torch.manual_seed(args.seed)
    f = open(args.output, "w", encoding="utf-8")
    for q in QUESTIONS:
        messages = [{"role": "user", "content": q}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        q_line = f"💬: {q}\n"
        a_line = f"🧠: {response}\n"
        sep = "-" * 60 + "\n\n"
        f.write(q_line + a_line + sep)
        print(q_line, end="")
        print(a_line, end="")
        print(sep, end="")

    f.close()
    print(f"✅ 评测完成，结果已保存到 {args.output}")


if __name__ == "__main__":
    main()
