import json
import math
import os
import queue
from collections import Counter

import torch
from torch import nn
from torch.autograd import Variable
from torch.optim import lr_scheduler
from transformers import LogitsProcessor
import time

# 主要使用这个类
class BasedOnProbabilityTransferLogits_Loacal_FP32_Processor(LogitsProcessor):
    def __init__(self, learning_rate, learning_epochs_nums, ensemble_weight, 
                 ensemble_model_output_ids_queue,
                 assist_model_score_queue,
                 main_model_probability_transfer_matrix_list,
                 assist_model_probability_transfer_matrix,
                 result_save_dir, main_model_tokenizer,
                 assist_model_tokenizer, device, device_compute,
                 early_stop_string_list=None):
        self.learning_rate = learning_rate
        self.assist_model_score_queue = assist_model_score_queue
        self.learning_epochs_nums = learning_epochs_nums
        self.ensemble_weight = ensemble_weight
        self.ensemble_model_output_ids_queue = ensemble_model_output_ids_queue
        self.main_model_probability_transfer_matrix_list = main_model_probability_transfer_matrix_list
        self.assist_model_probability_transfer_matrix = assist_model_probability_transfer_matrix
        self.result_save_dir = result_save_dir
        self.main_model_tokenizer = main_model_tokenizer
        self.assist_model_tokenizer = assist_model_tokenizer
        self.device = device
        self.device_compute = device_compute
        self.early_stop_string_list = early_stop_string_list 


    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # 记录日志
        # ensemble_process_file_path = os.path.join(self.result_save_dir,
        #                                           f'ensemble_lr{self.learning_rate}_anchor_point_count_all_learning_epochs_nums_5.log')
        main_model_only_flag = False
        # json_object = {}

        try:
            value = self.assist_model_score_queue.get(block=True, timeout=0.5)
            assist_model_generate_ids_logits = value
        except queue.Empty:
            print(f"aux model [not received]\n")
            assist_model_generate_ids_logits = []
            main_model_only_flag = True        

        if len(assist_model_generate_ids_logits) == 0:
            main_model_only_flag = True
        if math.fabs(self.learning_rate) <= 1e-6:
            main_model_only_flag = True
        # 这里是判断当前生成的token是否是eos
        if torch.argmax(scores).item() == self.main_model_tokenizer.eos_token_id:
            main_model_only_flag = True
        
        # early stop
        if self.early_stop_string_list is not None:
            for early_stop_string in self.early_stop_string_list:
                # 这里是不是不应该加 [1:]
                # early_stop_token = self.main_model_tokenizer(early_stop_string, return_tensors="pt", 
                #                                              add_special_tokens=False).input_ids.tolist()[0][1:]
                early_stop_token = self.main_model_tokenizer(early_stop_string, return_tensors="pt", 
                                                             add_special_tokens=False).input_ids.tolist()[0]
                last_token_count = len(early_stop_token)

                last_token_ids = input_ids.tolist()[0][-last_token_count:]
                if last_token_ids == early_stop_token:
                    scores[:, self.main_model_tokenizer.eos_token_id] = float('inf')
                    main_model_only_flag = True

        # 进行集成
        if not main_model_only_flag:
            main_model_generate_ids_logits = Variable(scores, requires_grad=True).to(torch.float32).to(
                self.main_model_probability_transfer_matrix_list[0].device)

            with torch.no_grad():
                main_model_generate_ids_probs = nn.functional.softmax(main_model_generate_ids_logits,
                                                                      dim=-1)

                # 计算相对表示概率
                main_model_relative_representation_probs = torch.mm(main_model_generate_ids_probs,
                                                                    self.main_model_probability_transfer_matrix_list[
                                                                        0]).to(self.device_compute)

                # 存储主模型和辅助模型的相对表示概率
                model_relative_representation_probs_list = [main_model_relative_representation_probs]
                # 通过 generation_config.json 将 num_beam 设置为1, 使用贪心搜索

                assist_model_generate_ids_probs = nn.functional.softmax(
                    assist_model_generate_ids_logits.to(torch.float32),
                    dim=-1).to(self.assist_model_probability_transfer_matrix.device)

                assist_model_relative_representation_probs = torch.mm(assist_model_generate_ids_probs,
                                                                        self.assist_model_probability_transfer_matrix).to(
                    self.device_compute)

                model_relative_representation_probs_list.append(assist_model_relative_representation_probs)

            # 计算集成后的概率
            average_probs = torch.zeros_like(main_model_relative_representation_probs)
            for weight, probs in zip(self.ensemble_weight, model_relative_representation_probs_list):
                average_probs += weight * probs

            # 进行模型优化, 反求初始词表概率
            torch.set_grad_enabled(True)
            main_model_generate_ids_logits = main_model_generate_ids_logits.to(self.device_compute).detach().clone().to(
                torch.float32)
            main_model_generate_ids_logits.requires_grad_(True)
            local_main_model_relative_representation_matrix = self.main_model_probability_transfer_matrix_list[0]
            local_learning_rate = self.learning_rate
            criterion = nn.KLDivLoss()

            optimizer = torch.optim.AdamW(params=[main_model_generate_ids_logits],
                                          lr=local_learning_rate,
                                          betas=(0.9, 0.999))

            scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=local_learning_rate / 4)

            for i in range(0, self.learning_epochs_nums):
                main_model_generate_ids_probs = nn.functional.softmax(main_model_generate_ids_logits, dim=-1).float()
                main_model_relative_representation_probs = torch.mm(main_model_generate_ids_probs,
                                                                    local_main_model_relative_representation_matrix)

                log_main_probs = torch.log(main_model_relative_representation_probs)
                loss = criterion(log_main_probs, average_probs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

            assist_device = self.assist_model_probability_transfer_matrix.device
            assist_model_generate_ids_logits = value.to(assist_device).detach().clone().to(torch.float32)
            assist_model_generate_ids_logits.requires_grad_(True)
            local_assist_model_relative_representation_matrix = self.assist_model_probability_transfer_matrix.to(assist_device)

            optimizer_assist = torch.optim.AdamW(params=[assist_model_generate_ids_logits], lr=local_learning_rate, betas=(0.9, 0.999))        

            scheduler_assist = lr_scheduler.CosineAnnealingLR(optimizer_assist, T_max=10, eta_min=local_learning_rate / 4)

            for i in range(0, self.learning_epochs_nums):
                assist_model_generate_ids_probs = nn.functional.softmax(assist_model_generate_ids_logits, dim=-1).float()
                assist_model_relative_representation_probs = torch.mm(assist_model_generate_ids_probs,
                                                                    local_assist_model_relative_representation_matrix)

                log_assist_probs = torch.log(assist_model_relative_representation_probs)
                loss = criterion(log_assist_probs, average_probs)

                optimizer_assist.zero_grad()
                loss.backward()
                optimizer_assist.step()
                scheduler_assist.step()
            # 结束训练, 并获取最终结果
            torch.set_grad_enabled(False)

            next_tokens_id = torch.argmax(main_model_generate_ids_logits, dim=-1)
            
            assist_next_tokens_id = torch.argmax(assist_model_generate_ids_logits, dim=-1)
            # start = time.perf_counter()
            # temp = next_tokens_id[0].item()
            # end = time.perf_counter()
            # print(f"时间1: {end - start}")

            self.ensemble_model_output_ids_queue.put(assist_next_tokens_id)


            return main_model_generate_ids_logits.to(self.device).detach()

        else:
            next_tokens_id = torch.argmax(scores, dim=-1)
            self.ensemble_model_output_ids_queue.put(next_tokens_id)
            return scores    

    def convert_bytes_to_str(self, obj):
        """Recursively convert bytes in a JSON object to strings."""
        if isinstance(obj, dict):
            return {k: self.convert_bytes_to_str(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self.convert_bytes_to_str(item) for item in obj]
        elif isinstance(obj, bytes):
            return obj.decode('utf-8', errors='replace')  # 或者使用其他合适的编码
        else:
            return obj


class BasedOnProbabilityTransferLogits_Loacal_FP32_digit_vote_Processor(LogitsProcessor):
    def __init__(self, learning_rate, learning_epochs_nums, ensemble_weight,
                 ensemble_model_output_ids_queue, assist_model_score_queue_list,
                 main_model_probability_transfer_matrix_list,
                 assist_model_probability_transfer_matrix_list, result_save_dir, main_model_tokenizer,
                 assist_model_tokenizer, device, device_compute, early_stop_string_list=None):
        self.learning_rate = learning_rate
        self.assist_model_score_queue_list = assist_model_score_queue_list
        self.learning_epochs_nums = learning_epochs_nums
        self.ensemble_weight = ensemble_weight
        self.ensemble_model_output_ids_queue = ensemble_model_output_ids_queue
        self.main_model_probability_transfer_matrix_list = main_model_probability_transfer_matrix_list
        self.assist_model_probability_transfer_matrix_list = assist_model_probability_transfer_matrix_list
        self.result_save_dir = result_save_dir
        self.main_model_tokenizer = main_model_tokenizer
        self.assist_model_tokenizer_list = assist_model_tokenizer
        self.device = device
        self.device_compute = device_compute
        self.early_stop_string_list = early_stop_string_list

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        ensemble_process_file_path = os.path.join(self.result_save_dir,
                                                  f'ensemble_lr{self.learning_rate}_anchor_point_count_all_learning_epochs_nums_5.log')
        main_model_only_flag = False
        json_object = {}

        assist_model_generate_ids_logits_list = []
        for index, queue_instance in enumerate(self.assist_model_score_queue_list):
            try:
                value = queue_instance.get(block=True, timeout=5)
                assist_model_generate_ids_logits_list.append(value)

            except queue.Empty:
                print(f"aux model{index}【not received】\n")
                assist_model_generate_ids_logits_list.append(None)
                main_model_only_flag = True

        if len(assist_model_generate_ids_logits_list) == 0:
            main_model_only_flag = True
        if math.fabs(self.learning_rate) <= 1e-6:
            main_model_only_flag = True
        if torch.argmax(scores).item() == self.main_model_tokenizer.eos_token_id:
            main_model_only_flag = True

        if self.early_stop_string_list is not None:
            for early_stop_string in self.early_stop_string_list:
                early_stop_token = self.main_model_tokenizer(early_stop_string, return_tensors="pt",
                                                             add_special_tokens=False).input_ids.tolist()[0][1:]
                last_token_count = len(early_stop_token)

                last_token_ids = input_ids.tolist()[0][-last_token_count:]
                if last_token_ids == early_stop_token:
                    scores[:, self.main_model_tokenizer.eos_token_id] = float('inf')
                    main_model_only_flag = True

        if self.main_model_tokenizer.decode(torch.argmax(scores).item()).isdigit():

            candidates_list = [self.main_model_tokenizer.decode(torch.argmax(scores).item())]
            for index, logits in enumerate(assist_model_generate_ids_logits_list):
                output = self.assist_model_tokenizer_list[index].decode(torch.argmax(logits).item())
                # if output.isdigit():
                candidates_list.append(output)
            counter = Counter(candidates_list)

            print(f"本轮数字投票集成:{candidates_list}")
            most_common_number = counter.most_common(1)[0][0]
            if most_common_number.isdigit():
                vote_result_token_id = self.main_model_tokenizer.convert_tokens_to_ids(f"{most_common_number}")
                self.ensemble_model_output_ids_queue.put(torch.tensor([vote_result_token_id]).to(self.device))
                json_object[f'digit_vote'] = candidates_list
                json_object[f'digit_vote_result'] = most_common_number
                with open(ensemble_process_file_path, "a+", encoding="utf-8") as process_file:
                    process_file.write(json.dumps(json_object, ensure_ascii=False) + '\n')

                output = torch.zeros_like(scores).to(self.device)
                output[:, vote_result_token_id] = float('inf')
                return output

        if not main_model_only_flag:

            main_model_generate_ids_logits = Variable(scores, requires_grad=True).to(torch.float32).to(
                self.main_model_probability_transfer_matrix_list[0].device)

            with torch.no_grad():
                main_model_generate_ids_probs = nn.functional.softmax(main_model_generate_ids_logits,
                                                                      dim=-1)

                # main_model_generate_ids_probs_values, main_model_generate_ids_probs_indices = torch.topk(
                #     main_model_generate_ids_probs, k=2)
                # json_object[f'origin_main_top_tokens'] = self.main_model_tokenizer.convert_ids_to_tokens(
                #     main_model_generate_ids_probs_indices.tolist()[0])

                main_model_relative_representation_probs = torch.mm(main_model_generate_ids_probs,
                                                                    self.main_model_probability_transfer_matrix_list[
                                                                        0]).to(self.device_compute)

                # main_model_relative_values, main_model_relative_indices = torch.topk(
                #     main_model_relative_representation_probs, k=2)
                # json_object[f'main_rel_values'] = main_model_relative_values.tolist()[0]
                # json_object[f'main_rel_indices'] = main_model_relative_indices.tolist()[0]

                model_relative_representation_probs_list = [main_model_relative_representation_probs]

                for index, (assist_model_generate_ids_logits, assist_model_probability_transfer_matrix) in enumerate(
                        zip(assist_model_generate_ids_logits_list,
                            self.assist_model_probability_transfer_matrix_list)):
                    assist_model_generate_ids_probs = nn.functional.softmax(
                        assist_model_generate_ids_logits.to(torch.float32),
                        dim=-1).to(assist_model_probability_transfer_matrix.device)

                    # values, indices = torch.topk(assist_model_generate_ids_probs, k=2)
                    # json_object[f'origin_aux_{index}_top_tokens'] = self.assist_model_tokenizer_list[
                    #     index].convert_ids_to_tokens(indices.tolist()[0])

                    assist_model_relative_representation_probs = torch.mm(assist_model_generate_ids_probs,
                                                                          assist_model_probability_transfer_matrix).to(
                        self.device_compute)

                    # assist_model_relative_values, assist_model_relative_indices = torch.topk(
                    #     assist_model_relative_representation_probs, k=2)
                    # json_object[f'aux_rel_values_{index}'] = assist_model_relative_values.tolist()[0]
                    # json_object[f'aux_rel_indices_{index}'] = assist_model_relative_indices.tolist()[0]

                    model_relative_representation_probs_list.append(assist_model_relative_representation_probs)

            # json_object[f'ensemble_weight'] = self.ensemble_weight

            average_probs = torch.zeros_like(main_model_relative_representation_probs)
            for weight, probs in zip(self.ensemble_weight, model_relative_representation_probs_list):
                average_probs += weight * probs

            # average_relative_probs_values, average_relative_probs_indices = torch.topk(
            #     average_probs, k=2)

            # json_object[f'average_rel_probs_values'] = average_relative_probs_values.tolist()[0]
            # json_object[f'average_rel_probs_indices'] = average_relative_probs_indices.tolist()[0]

            torch.set_grad_enabled(True)
            main_model_generate_ids_logits = main_model_generate_ids_logits.to(self.device_compute).detach().clone().to(
                torch.float32)
            main_model_generate_ids_logits.requires_grad_(True)
            local_main_model_relative_representation_matrix = self.main_model_probability_transfer_matrix_list[0].to(
                self.device_compute)
            local_learning_rate = self.learning_rate
            criterion = nn.KLDivLoss()

            optimizer = torch.optim.AdamW(params=[main_model_generate_ids_logits],
                                          lr=local_learning_rate,
                                          betas=(0.9, 0.999))

            scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=local_learning_rate / 4)

            for i in range(0, self.learning_epochs_nums):
                main_model_generate_ids_probs = nn.functional.softmax(main_model_generate_ids_logits, dim=-1).float()
                main_model_relative_representation_probs = torch.mm(main_model_generate_ids_probs,
                                                                    local_main_model_relative_representation_matrix)

                log_main_probs = torch.log(main_model_relative_representation_probs)
                loss = criterion(log_main_probs, average_probs)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                # main_model_generate_ids_logits_probs_values, main_model_generate_ids_logits_indices = torch.topk(
                #     torch.nn.functional.softmax(main_model_generate_ids_logits, dim=-1), k=2)
                # json_object[f'main_model_generate_ids_logits_probs_values_{i}'] = \
                #     main_model_generate_ids_logits_probs_values.tolist()[0]
                # json_object[f'main_model_generate_ids_logits_indices_{i}'] = \
                #     self.main_model_tokenizer.convert_ids_to_tokens(
                #         main_model_generate_ids_logits_indices.tolist()[0])

            torch.set_grad_enabled(False)

            next_tokens_id = torch.argmax(main_model_generate_ids_logits, dim=-1)

            # main_model_generate_ids_logits_probs_values, main_model_generate_ids_logits_indices = torch.topk(
            #     torch.nn.functional.softmax(main_model_generate_ids_logits, dim=-1), k=2)
            # json_object[f'main_model_generate_ids_logits_probs_values_final'] = \
            #     main_model_generate_ids_logits_probs_values.tolist()[0]
            # json_object[f'main_model_generate_ids_logits_indices_final'] = \
            #     self.main_model_tokenizer.convert_ids_to_tokens(
            #         main_model_generate_ids_logits_indices.tolist()[0])

            self.ensemble_model_output_ids_queue.put(next_tokens_id)
            # with open(ensemble_process_file_path, "a+", encoding="utf-8") as process_file:
            #     process_file.write(json.dumps(json_object, ensure_ascii=False) + '\n')

            return main_model_generate_ids_logits.to(self.device).detach()

        else:
            next_tokens_id = torch.argmax(scores, dim=-1)
            self.ensemble_model_output_ids_queue.put(next_tokens_id)
            return scores


