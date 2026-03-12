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

from src.main_model_thread_optimized import MainModelThread
from model_load import load_model, get_vocab_union_and_mapping, create_mapping_matrix
from src.assist_model_thread_optimized import AssistModelThread
torch_npu.npu.set_compile_mode(jit_compile=False)

# 忽略所有警告
warnings.filterwarnings("ignore")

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
        "--max_new_tokens", type=int, default=128,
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
                docker_info["container_id"] = content.split("/")[-1].strip()
    except FileNotFoundError:
        pass

    if os.path.exists("/.dockerenv"):
        docker_info["is_in_docker"] = True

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
    fusion_result_queue = queue.Queue()  # 主模型线程和辅助模型线程共享的队列
    assist_result_queue = queue.Queue()

    # qwen eos
    assist_eos_list = [tokenizers[1].encode("<|endoftext|>"), tokenizers[1].encode("<|im_end|>")]
    print(assist_eos_list)
    # 创建辅助模型线程

    start_time = time.perf_counter()
    assist_model_thread = AssistModelThread(
        model=assist_model,
        model_tokenizer=tokenizers[1],
        assist_model_input=assist_model_input,
        assist_result_queue=assist_result_queue,
        fusion_result_queue=fusion_result_queue,
        max_new_tokens=max_new_tokens,
        device=device_list[1],
        assist_eos_list=assist_eos_list
    )
    assist_model_thread.start()

    # 创建主模型线程
    main_model_thread = MainModelThread(
        main_model=main_model,
        tokenizers=tokenizers,
        information_dict=information_dict,
        assist_result_queue=assist_result_queue,
        fusion_result_queue=fusion_result_queue,
        vocab_union=vocab_union,
        index_to_vocab=index_to_vocab,
        mapping_matrices=mapping_matrices,
        device_compute=device_list[0],
        device=device_list[0],
        early_stop_string_list=early_stop_string_list,
        isTest=isTest,
        final_output_queue=final_output_queue,
        tokenizers_mapping=tokenizers_mapping,
        tokenizers_mapping_reverse=tokenizers_mapping_reverse,
        assist_eos_list=assist_eos_list
    )
    #token_count = 0
    main_model_thread.start()

    # 等待主模型线程完成
    main_model_thread.join()
    end_time = time.perf_counter()
    return end_time - start_time


if __name__ == "__main__":
    args = parse_arguments()

    main_model_path = current_path + args.main_model
    assist_model_path = current_path + args.assist_model
    max_new_tokens = args.max_new_tokens
    config_path = assist_model_path + "/config.json"

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    global_vocab_size = int(config.get("vocab_size", None))

    device_list = ["npu:0", "npu:1"]
    ensemble_weight = [0.5, 0.5]
    device_compute = "npu:0"

    early_stop_string_list = ["\n", "\s"]

    main_model, main_model_tokenizer, _ = load_model(main_model_path, device_list[0])
    assist_model, assist_model_tokenizer, _ = load_model(assist_model_path, device_list[1])

    tokenizers = [main_model_tokenizer, assist_model_tokenizer]
    vocab_union, tokenizers_mapping, index_to_vocab = get_vocab_union_and_mapping(tokenizers)

    tokenizers_mapping_reverse = []
    for tokenizer_mapping in tokenizers_mapping:
        reversed_dict = {}
        for k, v in tokenizer_mapping.items():
            reversed_dict.setdefault(v, []).append(k)
        tokenizers_mapping_reverse.append(reversed_dict)

    model_vocab_size_list = [len(tokenizers[0].get_vocab()), len(tokenizers[1].get_vocab())]
    print(f"主模型词表大小: {len(main_model_tokenizer.get_vocab())}")
    print(f"辅助模型词表大小: {len(assist_model_tokenizer.get_vocab())}")
    print(f"联合词表大小: {len(vocab_union)}")

    mapping_matrices = [
        create_mapping_matrix(mapping, len(vocab_union), vocab_size, device, global_vocab_size)
        for mapping, vocab_size, device in zip(
            tokenizers_mapping, model_vocab_size_list, device_list
        )
    ]

    final_output_queue = queue.Queue()
    
    # test_input_main_model = {"input": "The president of the United State is"}
    test_input_main_model = {"input": "唐朝在那一年创立"}
    test_input_assist_model = assist_model_tokenizer(test_input_main_model['input'], return_tensors='pt', add_special_tokens=False).to(device_list[1])
    model_inputs = [test_input_main_model, test_input_assist_model]
    _ = generate(tokenizers, model_inputs, main_model, assist_model, device_list, final_output_queue, tokenizers_mapping, tokenizers_mapping_reverse, isTest=True)
    
    # main_model_input = {"input": "The president of the United States is"}
    main_model_input = {"input": "唐朝在那一年创立"}
    assist_model_input = assist_model_tokenizer(main_model_input['input'], return_tensors="pt", add_special_tokens=False).to(device_list[1])
    model_inputs = [main_model_input, assist_model_input]

    print(model_inputs)
    print('begin', flush=True)

    infer_time = generate(tokenizers, model_inputs, main_model, assist_model, device_list, final_output_queue, tokenizers_mapping, tokenizers_mapping_reverse)

    print('end', flush=True)

    try:
        final_res = final_output_queue.get(block=True, timeout=1)
    except:
        print("生成失败.")
        sys.exit(1)

    def print_model_info(model, model_name):
        precision = model.dtype
        framework = "PyTorch"
        print(f"{model_name}使用的框架: {framework}")
        print(torch)
        print(f"{model_name}参数精度: {precision}")

    check_docker_environment()

    print(f"主模型: {args.main_model}, 主模型大小: {args.main_model.split('_')[0]}")
    print_model_info(main_model, "主模型")
    print(f"辅助模型: {args.assist_model}, 辅助模型大小: {args.assist_model.split('-')[1]}")
    print_model_info(assist_model, "辅助模型")
    print(f"卡数: {torch.npu.device_count()}")
    print(f"生成速度: {len(tokenizers[0](final_res)['input_ids']) / infer_time} tokens/s")
    print(f"模型输入: {main_model_input['input']}")
    print(f"模型输出: {final_res}")
