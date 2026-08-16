# MedicalGPT — Qwen2.5-1.5B 医疗大模型 SFT + DPO

> 基于开源项目 [shibing624/MedicalGPT](https://github.com/shibing624/MedicalGPT) 的二次开发，基座模型 [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)。
> 本仓库**只放我的增量贡献**（脚本 / 训练配置 / 评测结果），不含 MedicalGPT 源码与模型权重。

## 做了什么

对 Qwen2.5-1.5B-Instruct 做医疗领域微调，用 **LoRA(r=8, α=16)** 跑通 SFT → DPO，并做**三路对比评测**。

- **SFT**：1000 条医疗问答（shibing624/medical）
- **DPO**：1000 对偏好对（`chosen`=医生答复 / `rejected`=本草答复），由 `make_medical_dpo.py` 从 medical reward 数据构造
- **三路对比**：SFT / DPO-on-base / SFT+DPO

## 文件说明

| 文件 | 说明 |
|---|---|
| `make_medical_dpo.py` | 把 shibing624/medical 的 reward 数据转成 DPO 格式（chosen/rejected） |
| `make_lora_data.py` | 医疗 SFT 数据 → LoRA 训练集 |
| `make_dpo_saferlhf.py` | PKU-SafeRLHF → DPO 数据（MiniMind 阶段复用） |
| `eval_medical.py` | 固定 8 道医学题评测，支持 `--base_lora` + `--lora_model` 叠加 |
| `run_sft.sh` / `run_dpo.sh` / `run_orpo.sh` | 训练脚本（LoRA r=8 α=16，在 AutoDL 服务器上运行） |
| `sft_eval.txt` / `dpo_eval.txt` / `sft_dpo_v2_eval.txt` | 三路评测结果 |

## 关键结论 / 踩坑

- **peft_path 未生效**：训练配置里的 peft 路径未真正加载，需手动 `PeftModel.from_pretrained` 叠加 LoRA。
- **DPO 过度优化**：DPO 后回答明显变长、细节增多，但伴随**编造细节**，可信度反而下降。
- **灾难性遗忘**：对齐阶段英文能力退化。
- **trl 版本无 ORPO**：当前 trl 版本不含 ORPO，ORPO 未落地（已如实记录）。

> 核心结论与 MiniMind 一致：**对齐改"怎么说"，难改"说什么"。**

## 评测

固定 8 道医学题（高血压 / 发烧 / 糖尿病 / 感冒流感 / 骨质疏松 / 抑郁症 / 胃溃疡 / 心脑血管），
解码参数一致（`temperature=0.7, top_p=0.9, max_new_tokens=512, seed=42`），唯一变量是训练阶段。
结果见 `*_eval.txt`。

## 来源与许可

- 方法基于 [shibing624/MedicalGPT](https://github.com/shibing624/MedicalGPT)（Apache-2.0），基座 Qwen2.5-1.5B-Instruct（Apache-2.0）。
- 本仓库仅含个人增量贡献。
