import argparse
import os
import json
import queue
import sys
import time
import warnings

import torch
import torch_npu

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.main_model_thread_test import MainModelThread
from model_load import load_model, get_vocab_union_and_mapping, create_mapping_matrix
from src.assist_model_thread import AssistModelThread
from src.utils import extract_model_name, extract_model_size
torch_npu.npu.set_compile_mode(jit_compile=False)

# 忽略所有警告
warnings.filterwarnings("ignore")

import torch.autograd.profiler as profiler

current_path = "/home/ltt/lmm-ascend-check/test4-mix-model-infer/"

def parse_arguments():
    """
    解析命令行参数
    """
    parser = argparse.ArgumentParser(description="Main script for model inference")
    parser.add_argument(
        "--main_model", type=str, required=True,
        help="Path to the main model directory"
    )
    parser.add_argument(
        "--assist_model", type=str, required=True,
        help="Path to the assist model directory"
    )
    parser.add_argument(
        "--max_new_tokens", type=int, default=64,
        help="Maximum number of new tokens to generate"
    )
    return parser.parse_args()


def check_docker_environment():
    """
    检查当前是否运行在 Docker 容器中，并打印容器相关信息
    """
    docker_info = {"is_in_docker": False, "container_id": None}

    # 检查 cgroup 文件以确定是否运行在 Docker 容器中
    try:
        with open("/proc/1/cgroup", "r") as f:
            content = f.read()
            if "docker" in content or "kubepods" in content:
                docker_info["is_in_docker"] = True
                # 提取容器 ID（通常是 cgroup 文件中的最后一段）
                docker_info["container_id"] = content.split("/")[-1].strip()
    except FileNotFoundError:
        pass

    # 检查环境变量
    if os.path.exists("/.dockerenv"):
        docker_info["is_in_docker"] = True

    # 打印 Docker 信息
    if docker_info["is_in_docker"]:
        print("当前运行在 Docker 容器中.")
        if docker_info["container_id"]:
            print(f"容器 ID: {docker_info['container_id']}")
        else:
            print("无法获取容器 ID.")
    else:
        print("当前未运行在 Docker 容器中.")
    return docker_info

def generate(tokenizers, model_inputs, main_model, assist_model, device_list, final_output_queue, tokenizers_mapping, tokenizers_mapping_reverse, isTest=False):
    information_dict = {}

    main_model_input = model_inputs[0]
    assist_model_input = model_inputs[1]

    information_dict['main_model_input'] = main_model_input
    information_dict['max_new_tokens'] = max_new_tokens
    information_dict['ensemble_weight'] = ensemble_weight

    # 用于多线程进行数据传输
    ensemble_model_output_ids_queue = queue.Queue()
    assist_model_score_queue = queue.Queue()

    # qwen eos
    qwen_eos_list = [tokenizers[1].encode("<|endoftext|>"), tokenizers[1].encode("<|im_end|>")]

    main_model_thread = MainModelThread(main_model=main_model,
                                        tokenizers=tokenizers,
                                        information_dict=information_dict,
                                        ensemble_model_output_ids_queue=ensemble_model_output_ids_queue,
                                        vocab_union=vocab_union,
                                        index_to_vocab=index_to_vocab,
                                        assist_model_score_queue=assist_model_score_queue,
                                        mapping_matrices=mapping_matrices,
                                        device_compute=device_list[0],
                                        device=device_list[0],
                                        early_stop_string_list=early_stop_string_list,
                                        isTest=isTest,
                                        final_output_queue=final_output_queue,
                                        tokenizers_mapping=tokenizers_mapping,
                                        tokenizers_mapping_reverse=tokenizers_mapping_reverse
                                        )
    token_count = 0
    main_model_thread.start()

    for _ in range(max_new_tokens):
        assist_model_thread = AssistModelThread(model=assist_model,
                                                model_tokenizer=tokenizers[1],
                                                assist_model_input=assist_model_input,
                                                assist_model_score_queue=assist_model_score_queue,
                                                device=device_list[1],
                                                )
        assist_model_thread.start()
        assist_model_thread.join()
        
        if max_new_tokens != 1:
            try:
                ensemble_model_generate_next_id = ensemble_model_output_ids_queue.get(block=True, timeout=1)
                token_count += 1
            except:
                break
            if ensemble_model_generate_next_id in qwen_eos_list:
                break

            next_token_id = torch.tensor(ensemble_model_generate_next_id, device=device_list[1])
            assist_model_input['input_ids'] = torch.cat((assist_model_input['input_ids'][0], next_token_id), dim=0).unsqueeze(0)

    main_model_thread.join()
    return token_count


# 主程序入口
if __name__ == "__main__":
    # 解析命令行参数
    args = parse_arguments()

    # 获取命令行参数
    main_model_path = current_path + args.main_model
    assist_model_path = current_path + args.assist_model
    max_new_tokens = args.max_new_tokens
    config_path = assist_model_path + "/config.json"

    # 读取并解析 JSON 文件
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # 获取 vocab_size 的值
    global_vocab_size = int(config.get("vocab_size", None))

    device_list = ["npu:0", "npu:1"]
    ensemble_weight = [0.5, 0.5]
    device_compute = "npu:0"

    early_stop_string_list = ["\n"]

    # 加载模型和 tokenizer
    main_model, main_model_tokenizer, _ = load_model(main_model_path, device_list[0])
    model_inputs = main_model_tokenizer('I enjoy walking with my cute dog', return_tensors='pt').to(device_compute)
    greedy_output = main_model.generate(**model_inputs, max_new_tokens=400)
    print("Output:\n" + 100 * '-')
    print(main_model_tokenizer.decode(greedy_output[0], skip_special_tokens=True))
    # assist_model, assist_model_tokenizer, _ = load_model(assist_model_path, device_list[1])

    # tokenizers = [main_model_tokenizer, assist_model_tokenizer]

    # # 联合词表
    # # vocab_union: 联合词表  ("词1", "词2", "词3", ...)
    # # tokenizers_mapping: 同一单词原本词表id到联合词表id  [{词表1id: 联合词表id}, {词表2id: 联合词表id}]
    # # index_to_vocab: 联合词表id到联合词表对应单词  {联合词表id1: 单词1, 联合词表id2: 单词2}
    # vocab_union, tokenizers_mapping, index_to_vocab = get_vocab_union_and_mapping(tokenizers)

    # tokenizers_mapping_reverse = []
    # for tokenizer_mapping in tokenizers_mapping:
    #     reversed_dict = {}
    #     for k, v in tokenizer_mapping.items():
    #         reversed_dict.setdefault(v, []).append(k)
    #     tokenizers_mapping_reverse.append(reversed_dict)

    # model_vocab_size_list = [len(tokenizers[0].get_vocab()), len(tokenizers[1].get_vocab())]
    # # 打印词表大小
    # print(f"主模型词表大小: {len(main_model_tokenizer.get_vocab())}")
    # print(f"辅助模型词表大小: {len(assist_model_tokenizer.get_vocab())}")
    # print(f"联合词表大小: {len(vocab_union)}")

    # # 构造映射矩阵
    # # mapping_matrix: vocab_size*union_vocab_size的系数矩阵，作为映射使用
    # mapping_matrices = [
    #     create_mapping_matrix(mapping, len(vocab_union), vocab_size, device, global_vocab_size)
    #     for mapping, vocab_size, device in zip(
    #         tokenizers_mapping, model_vocab_size_list, device_list
    #     )
    # ]

    # # ===========================================================
    # # 模型输入
    # main_model_input = {"input": "The president of the United States is"}

    # test_input_main_model = {"input": "The president of the United States is"}
    # test_input_assist_model = assist_model_tokenizer(test_input_main_model['input'], return_tensors='pt', add_special_tokens=False).to(device_list[1])

    # final_output_queue = queue.Queue()

    # input = main_model_input['input']
    # assist_model_input = assist_model_tokenizer(input, return_tensors="pt", add_special_tokens=False).to(device_list[1])

    # # =============================================================
    # # warmup
    # model_inputs = [test_input_main_model, test_input_assist_model]
    # _ = generate(tokenizers, model_inputs, main_model, assist_model, device_list, final_output_queue, tokenizers_mapping, tokenizers_mapping_reverse, isTest=True)

    # # =============================================================
    # model_inputs = [main_model_input, assist_model_input]
    # print(model_inputs)
    # print('begin', flush=True)
    # start_time = time.perf_counter()
    # token_count = generate(tokenizers, model_inputs, main_model, assist_model, device_list, final_output_queue, tokenizers_mapping, tokenizers_mapping_reverse)
    # end_time = time.perf_counter()
    # print('end', flush=True)
    # # 从main_model_thread获取生成结果
    # try:
    #     final_res = final_output_queue.get(block=True, timeout=1)
    # except:
    #     print("生成失败.")
    #     sys.exit(1)
    # # =============================================================
    # def print_model_info(model, model_name):
    #     precision = model.dtype  # 获取模型参数的精度
    #     framework = "PyTorch"
    #     print(f"{model_name}使用的框架: {framework}")
    #     print(torch)
    #     print(f"{model_name}参数精度: {precision}")

    # # 检查是否运行在 Docker 容器中
    # check_docker_environment()

    # print(f"主模型: {args.main_model}, 主模型大小: {args.main_model.split('_')[0]}")
    # print_model_info(main_model, "主模型")
    # print(f"辅助模型: {args.assist_model}, 辅助模型大小: {args.assist_model.split('-')[1]}")
    # print_model_info(assist_model, "辅助模型")
    # print(f"卡数: {torch.npu.device_count()}")
    # print(f"生成速度: {token_count / (end_time - start_time)} tokens/s")
    # print(f"模型输入: {main_model_input['input']}")
    # print(f"模型输出: {final_res}")
