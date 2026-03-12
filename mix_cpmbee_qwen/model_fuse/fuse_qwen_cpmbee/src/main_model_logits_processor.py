import queue

import torch
from transformers import LogitsProcessor

from transformers.generation.utils import *

# 主要使用这个类
class MainModel_Logits_Processor(LogitsProcessor):
    def __init__(self, ensemble_weight, 
                 ensemble_model_output_ids_queue,
                 assist_model_score_queue,
                 mapping_matrices, tokenizers, device, device_compute,
                 vocab_union, index_to_vocab,
                 early_stop_string_list=None):
        self.assist_model_score_queue = assist_model_score_queue
        self.ensemble_weight = ensemble_weight
        self.ensemble_model_output_ids_queue = ensemble_model_output_ids_queue
        self.mapping_matrices = mapping_matrices
        self.tokenizers = tokenizers
        self.device = device
        self.device_compute = device_compute
        self.early_stop_string_list = early_stop_string_list 
        self.vocab_union = vocab_union
        self.index_to_vocab = index_to_vocab
        self.main_model_only_flag = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # 这里是判断当前生成的token是否是eos
        # if torch.argmax(scores).item() == self.tokenizers[0].eos_token_id:
        #     self.main_model_only_flag = True
        # 等待辅助模型的输出
        if not self.main_model_only_flag:
            try:
                value = self.assist_model_score_queue.get(block=True, timeout=1)
                assist_model_logits = value
            except queue.Empty:
                assist_model_logits = []
                self.main_model_only_flag = True    
            
        # early stop
        if self.early_stop_string_list is not None:
            for early_stop_string in self.early_stop_string_list:
                early_stop_token = self.tokenizers[0](early_stop_string, return_tensors="pt", 
                                                             add_special_tokens=False).input_ids.tolist()[0]
                last_token_count = len(early_stop_token)

                last_token_ids = input_ids.tolist()[0][-last_token_count:]
                if last_token_ids == early_stop_token:
                    scores[:, self.tokenizers[0].eos_token_id] = float('inf')
                    self.main_model_only_flag = True

        # 进行集成
        if not self.main_model_only_flag:
            # 先对得到的logits做softmax
            main_model_logits = torch.nn.functional.softmax(scores, dim=-1)
            assist_model_logits = torch.nn.functional.softmax(assist_model_logits, dim=-1)

            tmp_outputs = [main_model_logits, assist_model_logits]
            
            merged_token_ids = self.merge_and_convert_tokens(
            tmp_outputs,
            self.tokenizers,
            self.mapping_matrices,
            self.vocab_union,
            self.index_to_vocab,
            self.device_compute,
            self.ensemble_weight
            )
            output = torch.zeros_like(main_model_logits)
            output[0][merged_token_ids[0][0][0]] = 1
            
            self.ensemble_model_output_ids_queue.put(merged_token_ids[1][0])

            return output.to(self.device).detach()

        else:
            next_tokens_id = torch.argmax(scores, dim=-1)
            self.ensemble_model_output_ids_queue.put(next_tokens_id)
            return scores    

    def merge_and_convert_tokens(
        self, 
        outputs,
        tokenizers,
        mapping_matrices,
        vocab_union,
        index_to_vocab,
        device_compute,
        ensemble_weight
    ):
        eos_token_list = []
        eos_token_list.extend(["<|end_of_text|>", "<|endoftext|>", "<|im_end|>", "<|end|>"])

        merged_probs = torch.zeros((outputs[0].size(0), len(vocab_union)), device=device_compute)

        # print(f"cpmbee生成的token: {tokenizers[0].decode(torch.argmax(outputs[0]))}")
        # print(f"qwen生成的token: {tokenizers[1].decode(torch.argmax(outputs[1]))}")

        # 如果qwen生成了eos_token, 那就终止生成.
        if (tokenizers[1].decode(torch.argmax(outputs[1])) in eos_token_list):
            max_tokens = tokenizers[1].decode(torch.argmax(outputs[1]))
            batch_token_ids = [[[tokenizers[0].eos_token_id]], [tokenizers[1].encode(max_tokens)]]
            self.main_model_only_flag = True
            return batch_token_ids
        
        # logit集成
        for output, mapping_matrix, weight in zip(outputs, mapping_matrices, ensemble_weight):
            transformed_probs = torch.sparse.mm(output.to('cpu', dtype=torch.float32), mapping_matrix.to('cpu')).to(device_compute)
            merged_probs += transformed_probs * weight

        batch_token_ids = [
            [] for _ in range(len(tokenizers))
        ]  

        # 这里实际上需要判断, 如果cpmbee生成了两个token, 就选择下一个最大的token
        while(1):
            max_token_indices = torch.argmax(merged_probs, dim=1)
            max_tokens = [index_to_vocab[index.item()] for index in max_token_indices][0]
            # cpmbee
            if max_tokens in eos_token_list:
                token_id = [tokenizers[0].eos_token_id]
                batch_token_ids[0].append(token_id)
                break
            else:
                token_id = tokenizers[0].encode(max_tokens, add_special_tokens=False)
                if (len(token_id) > 1):
                    merged_probs[0][max_token_indices[0]] = 0
                else:
                    batch_token_ids[0].append(token_id)
                    break
        # qwen
        if max_tokens in eos_token_list:
            token_id = [tokenizers[1].encode(max_tokens)]
        else:
            token_id = tokenizers[1].encode(max_tokens, add_special_tokens=False)
        batch_token_ids[1].append(token_id)

        # print(f"最终生成的token: {max_tokens}")
        # print(f"cpmbee的tokenid: {batch_token_ids[0]}, 对应的token: {tokenizers[0].decode(batch_token_ids[0][0])}")
        # print(f"qwen的tokenid: {batch_token_ids[1]}, 对应的token: {tokenizers[1].decode(batch_token_ids[1][0])}")
        return batch_token_ids



