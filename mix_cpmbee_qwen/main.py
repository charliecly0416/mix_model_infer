import json
import logging
import os
import queue
import sys
import time

import torch
import torch_npu
from tqdm import tqdm
from transformers import LogitsProcessorList, TextStreamer

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.instruction_generate import demon_prompt_generate, task_instruction_generate

import argparse
from src.main_model_thread import MainModelThread
from src.model_load import load_model
from src.assist_model_thread import AssistModelThread
from src.logits_processor.model_processor_factory import ModelProcessorFactory
from utils.answer_extract import answer_extract
import time
import warnings
torch_npu.npu.set_compile_mode(jit_compile=False)

# 忽略所有警告
warnings.filterwarnings("ignore")


learning_rate = 0.2
learning_epochs_nums = 5
run_mode = "dev"
logits_processor = "based_on_probility_transfer_logits_fp32_processor"
config_path = "/home/ltt/lmm-ascend-check/test4-mix-model-infer/mix_cpmbee_qwen/TriviaQA/qwen+cpmbee.json"
device_list = ["npu:0", "npu:1"]
ensemble_weight = [0.6, 0.4]
device_compute = "npu:0"

# 加载配置文件
with open(config_path, 'r', encoding='utf-8') as f:
    config_json = json.load(f)

model_paths = config_json["model_path"]
assist_model_count = len(model_paths) - 1

# 主模型
main_model_path = config_json["model_path"]["main_model_path"]
main_model_probability_transfer_matrix_path = config_json["probability_transfer_matrix_path"]["main_model_path"]
main_model_system_template = config_json["prompt_template"]["main_model_system_template"]

dev_file_path = config_json["file_path"]["dev_file_path"]
test_file_path = config_json["file_path"]["test_file_path"]
demon_file_path = config_json["file_path"]["demon_file_path"]

instruction = config_json["prompt_template"]["instruction"]
instruction_parameter = config_json["prompt_template"]["instruction_parameter"]
max_new_tokens = config_json["run_parameter"]["max_new_tokens"]

demon_parameter = config_json["prompt_template"]["demon_parameter"]
result_process_parameter = config_json["result_process_parameter"]
logits_processor_mode = "based_on_probility_transfer_logits_fp32_processor"

try:
    early_stop_string_list = result_process_parameter["early_stop_string_list"]
except:
    early_stop_string_list = None

# 结果保存目录
result_save_dir = "deepen/res"

# 加载主模型
main_model, main_model_tokenizer, main_model_streamer = load_model(main_model_path, device_list[0])

# assist_model_tokenizer_list = []
main_model_probability_transfer_matrix_list = []
# assist_model_probability_transfer_matrix_list = []

# 加载辅助模型
if assist_model_count != 0:
    main_model_probability_transfer_matrix = torch.load(main_model_probability_transfer_matrix_path, map_location=device_compute)
    main_model_probability_transfer_matrix_list = [main_model_probability_transfer_matrix]
    # 辅助模型位于 npu:1 上
    for index in range(1, assist_model_count + 1):
        assist_model, assist_model_tokenizer, _ = load_model(
            config_json["model_path"]["assist_model" + str(index) + "_path"], device_list[index]
        )

        assist_model_system_template = config_json["prompt_template"]["assist_model" + str(index) + "_system_template"]

        assist_model_probability_transfer_matrix = torch.load(config_json["probability_transfer_matrix_path"]["assist_model" + str(index) + "_path"], map_location=device_list[index])

# =============================================================
# contents = [{"input": "今天天气很好，我和妈妈一起去公园，"}]

line = {"text": "今天天气很好，我和妈妈一起去公园，", "prompt": "续写这段话"}
task_instruction = task_instruction_generate(line, instruction_parameter)

# 不使用demon
demon_instruction = ""
demon_count = 0

# final_input_prompt = instruction + demon_instruction + task_instruction

final_input_prompt = {
    "input": "今天天气是真的", 
    "prompt": "往后续写200字", 
    "<ans>": ""
  }

# main_model_input = main_model_system_template.format(final_input_prompt)

main_model_input = final_input_prompt

information_key_list = demon_parameter['key']
information_dict = {}
for key in information_key_list:
    information_dict[key] = line[key]
information_dict['main_model_input'] = main_model_input
information_dict['demon_count'] = demon_count
information_dict['task_instruction'] = task_instruction
information_dict['max_new_tokens'] = max_new_tokens
information_dict['result_process_parameter'] = result_process_parameter
information_dict['logits_processor_mode'] = logits_processor_mode
information_dict['ensemble_weight'] = ensemble_weight

# 用于多线程进行数据传输
ensemble_model_output_ids_queue = queue.Queue()

assist_model_score_queue = queue.Queue()
# assist_model_input_list.append(assist_model_system_template_list[index].format(final_input_prompt))

text = final_input_prompt['input']
prompt = final_input_prompt['prompt']
input = prompt + ": " + text
# print(f"辅助模型输入: {input}")
model_input_ids = assist_model_tokenizer(input, return_tensors="pt", add_special_tokens=False).to(device_list[1])
assist_model_input = model_input_ids


# decode 耗时 0.0003
start = time.perf_counter()
temp = assist_model_tokenizer.decode(model_input_ids['input_ids'][0])
print(f"解码耗时: {time.perf_counter() - start}")



main_model_thread = MainModelThread(main_model=main_model,
                                    main_model_tokenizer=main_model_tokenizer,
                                    assist_model_tokenizer=assist_model_tokenizer,
                                    information_dict=information_dict,
                                    learning_rate=learning_rate,
                                    learning_epochs_nums=learning_epochs_nums,
                                    result_save_dir=result_save_dir,
                                    ensemble_model_output_ids_queue=ensemble_model_output_ids_queue,
                                    assist_model_score_queue=assist_model_score_queue,
                                    main_model_probability_transfer_matrix_list=main_model_probability_transfer_matrix_list,
                                    assist_model_probability_transfer_matrix=assist_model_probability_transfer_matrix,
                                    device_compute=device_list[0],
                                    device=device_list[0],
                                    early_stop_string_list=early_stop_string_list
                                    )
token_count = 0

start_time_total = time.time()

main_model_thread.start()

for i in range(max_new_tokens):
    generate_start = time.perf_counter()

    assist_model_thread = AssistModelThread(model=assist_model,
                                            model_tokenizer=assist_model_tokenizer,
                                            assist_model_input=assist_model_input,
                                            assist_model_score_queue=assist_model_score_queue,
                                            device=device_list[1],
                                            result_save_dir=result_save_dir
                                            )
    assist_model_thread.start()

    assist_model_thread.join()
    # print(f"辅助线程生成token耗时: {time.perf_counter() - generate_start}")

    if max_new_tokens != 1:
        # 如果队列为空, 就阻塞线程
        try:
            ensemble_model_generate_next_id = ensemble_model_output_ids_queue.get(block=True,
                                                                                    timeout=5 + 0.0167 * max_new_tokens)
            token_count += 1
   
            # logging.info(
            #     f'{i}, {main_model_tokenizer.convert_ids_to_tokens(ensemble_model_generate_next_id)}')
            # print(i, main_model_tokenizer.convert_ids_to_tokens(ensemble_model_generate_next_id))
        except:
            # print("ensemble model output is nan! ")
            break

        # next_id = assist_model_input(ensemble_model_generate_next_id, return_tensors="pt", add_special_tokens=False).to(device_list[1])
        # start = time.perf_counter()
        # assist_model_input['input_ids'] = torch.cat((assist_model_input['input_ids'][0], ensemble_model_generate_next_id), dim=0).unsqueeze(0)
        # end = time.perf_counter()
        # print(f"cat 操作耗时: {end - start}")
        # 解码
        start = time.perf_counter()
        temp = assist_model_tokenizer.decode(assist_model_input['input_ids'][0])
        print(f"解码耗时: {time.perf_counter() - start}")
        generate_end = time.perf_counter()
        print(f"生成一个token花费时间: {generate_end - generate_start}")
main_model_thread.join()
total_time = time.time() - start_time_total
# total_time = ensemble_model_output_ids_queue.get(block=True,
#                                                                 timeout=5 + 0.0167 * max_new_tokens)
print(f"一共生成token: {token_count}")
print(f"生成速度: {token_count / total_time} token/s")
