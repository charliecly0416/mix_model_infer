# Mix Model Inference

基于概率转移矩阵的异构大语言模型集成推理框架。通过在 token 级别融合多个不同架构的 LLM（如 CPM-Bee 和 Qwen），实现优于单模型的推理效果。

## 项目简介

本项目实现了两种异构大模型融合方法：

| 方法 | 位置 | 说明 |
|------|------|------|
| 方法一：基于概率转移矩阵的深度并行协作 | `mix_cpmbee_qwen/src/` | 需预计算转移矩阵，性能较低 |
| 方法二：将 token 生成视为分类问题的集成 | `mix_cpmbee_qwen/model_fuse/` | **推荐使用**，性能达标 |

### 参考文献

- *Ensemble Learning for Heterogeneous Large Language Models with Deep Parallel Collaboration* (方法一)
- *Breaking the Ceiling of the LLM Community by Treating Token Generation as a Classification for Ensembling* (方法二)

## 架构概览

```
用户输入
    |
    v
[主模型线程] ──生成 token──> 集成 Logits Processor
                                    |
[辅助模型线程] ──生成 logits──────>  |
                                    v
                           概率转移 & 融合 (加权平均)
                                    |
                                    v
                              选取最终 token
                                    |
                              (重复直到 EOS)
                                    |
                                    v
                                输出结果
```

核心思路：主模型和辅助模型通过多线程并行生成，在 logits 层面通过概率转移矩阵将不同词表空间对齐后进行加权融合。

## 支持的模型

- **主模型**: CPM-Bee-2B, 9G7B_MHA
- **辅助模型**: Qwen-7B-Chat, Qwen-14B-Chat

## 环境要求

- Python 3.9
- 华为昇腾 NPU (Ascend Atlas)
- CANN 8.0.RC2
- Docker (推荐)

### 驱动版本

```
npu-smi 24.1.rc2
CANN: 8.0.RC2
```

## 安装

```bash
conda create --name fuse_model python=3.9
conda activate fuse_model
cd mix_cpmbee_qwen/model_fuse/fuse_qwen_cpmbee
pip install -r requirements.txt
```

### 主要依赖

| 依赖 | 版本 |
|------|------|
| torch | 2.3.1 |
| torch-npu | 2.3.1 |
| transformers | 4.42.0 |
| accelerate | 0.30.1 |
| deepspeed | 0.15.2 |

## 使用方法

### 方法二（推荐）

```bash
cd mix_cpmbee_qwen/model_fuse/fuse_qwen_cpmbee

# 使用 Qwen-7B-Chat 作为辅助模型
python main.py --main_model "9G7B_MHA" --assist_model "Qwen-7B-Chat" --max_new_tokens 1000

# 使用 Qwen-14B-Chat 作为辅助模型
python main.py --main_model "9G7B_MHA" --assist_model "Qwen-14B-Chat"
```

### 方法一（研究用）

```bash
cd mix_cpmbee_qwen

# 需先预计算概率转移矩阵
python src/transfer_matrix/cal_and_save_transfer_matrix.py

# 运行推理
python main.py
```

### Docker 部署

```bash
docker run -it -u root -d --ipc=host --network=host \
  --device=/dev/davinci3 \
  --device=/dev/davinci1 \
  --device=/dev/davinci_manager \
  --device=/dev/devmm_svm \
  --device=/dev/hisi_hdc \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /path/to/project:/workspace \
  --name mix_model_infer ascend_base_ubuntu:22.04-cann8.0.RC2 tail -f /dev/null

docker exec -it mix_model_infer bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

## 运行结果示例

以中翻英任务为例（输入: "今天天气很好，很适合出去玩"，prompt: "翻译成英文"）：

| 模型 | 生成速度 | 输出 |
|------|---------|------|
| 融合模型 (CPM-Bee-2B + Qwen-7B) | 6.40 tokens/s | It's a fine day today, and it's very suitable for going out. |
| Qwen-7B 单模型 | 18.01 tokens/s | The weather is very nice today. It's suitable to go out to play. |
| CPM-Bee-2B 单模型 | 11.11 tokens/s | It's a lovely day, and the weather is perfect for going out... |

融合模型在翻译质量上有所提升，输出更加简洁准确。

## 项目结构

```
mix_model_infer/
├── README.md
├── infer.py                          # 单模型推理测试
├── test.py                           # 词表映射测试
│
└── mix_cpmbee_qwen/                  # 核心项目目录
    ├── main.py                       # 方法一入口
    ├── README.md                     # 方法说明文档
    │
    ├── src/                          # 方法一：概率转移矩阵方法
    │   ├── main_model_thread.py      # 主模型线程
    │   ├── assist_model_thread.py    # 辅助模型线程
    │   ├── model_load.py             # 模型加载
    │   ├── instruction_generate.py   # Few-shot prompt 生成
    │   ├── logits_processor/         # Logits 融合处理器
    │   └── transfer_matrix/          # 概率转移矩阵计算
    │
    ├── model_fuse/                   # 方法二：分类集成方法（推荐）
    │   └── fuse_qwen_cpmbee/
    │       ├── main.py               # 主入口 (CLI)
    │       ├── main_test.py          # 测试版本
    │       ├── main_optimized.py     # 性能优化版本
    │       ├── model_load.py         # 模型加载 & 词表联合
    │       ├── requirements.txt      # 依赖列表
    │       └── src/                  # 线程 & 处理器实现
    │
    ├── dataset/                      # 评估数据集
    │   ├── wikipedia-dev-1900.jsonl
    │   ├── wikipedia-test-6000.jsonl
    │   └── wikipedia-demon-all_sample5_seed42.jsonl
    │
    ├── utils/                        # 工具函数
    │   ├── answer_extract.py         # 答案提取
    │   ├── calculate/                # 相似度计算
    │   └── evaluate/                 # 评估脚本 (EM, GSM, NQ)
    │
    ├── TriviaQA/                     # TriviaQA 任务配置
    └── res/                          # 实验结果
```

## 评估

项目提供多个评估脚本，支持以下指标：

- **Exact Match (EM)**: `utils/evaluate/EM_dir_test.py`
- **Grade School Math (GSM)**: `utils/evaluate/GSM_dir_test.py`
- **Natural Questions (NQ)**: `utils/evaluate/utils/NQ_evaluate_predictions.py`

## 注意事项

- 概率转移矩阵文件（`.pth`）体积较大（约 55GB），未包含在仓库中，需自行计算生成
- 模型权重需从 HuggingFace 或其他渠道单独下载
- 运行需要至少 2 张昇腾 NPU 卡

## License

本项目仅供学术研究使用。
