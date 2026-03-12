from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch_npu
import time  # 用于计时

# 示例问题：问答任务
questions = [
    "The president of the United States is"
]

# 加载模型和分词器
model_name = "/home/ltt/lmm-ascend-check/test4-mix-model-infer/2b_sft_model"
#model_name = "./9G7B_MHA/"
# model_name = "./Qwen-7B-Chat/"
tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left', truncation_side='left', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="npu:0", trust_remote_code=True).to("npu:0")
print("EOS Token:", tokenizer.eos_token)

# 设置生成参数
max_tokens = 64  # 最大生成长度
temperature = 0.8  # 控制生成的随机性
top_p = 0.95  # 控制生成结果的多样性

# 遍历问题并生成答案
for question in questions:
    # 将问题转为模型输入格式
    input_ids = tokenizer(question, return_tensors="pt", add_special_tokens=False).to("npu:0")
    # 开始计时
    start_time = time.perf_counter()

    # 使用模型生成答案
    outputs = model.generate(
        input_ids["input_ids"],
        max_new_tokens=len(input_ids["input_ids"]) + max_tokens,
        temperature=temperature,  # 控制生成的随机性
        top_p=top_p,  # 控制生成的多样性
        do_sample=True,  # 使用采样生成
        pad_token_id=tokenizer.eos_token_id  # 避免生成时出现警告
    )

    # 结束计时
    end_time = time.perf_counter()

    # 解码生成的文本
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # 打印问答结果
    print(f"Question: {question!r}\nAnswer: {answer!r}\n")

    # 打印推理时间
    elapsed_time = end_time - start_time
    print(f"Inference time: {elapsed_time:.4f} seconds")
    print("Tokens per second:", (len(input_ids["input_ids"]) + max_tokens) / elapsed_time)