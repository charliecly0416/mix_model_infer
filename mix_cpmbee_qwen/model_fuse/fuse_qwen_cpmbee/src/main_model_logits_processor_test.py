import queue

import torch
from transformers import LogitsProcessor

from transformers.generation.utils import *

# 主要使用这个类
class MainModel_Logits_Processor(LogitsProcessor):
    def __init__(self, ensemble_weight, 
                 ensemble_model_output_ids_queue,
                 assist_model_score_queue, tokenizers_mapping_reverse,
                 mapping_matrices, tokenizers, device, device_compute,
                 vocab_union, index_to_vocab, tokenizers_mapping,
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
        self.tokenizers_mapping = tokenizers_mapping
        self.tokenizers_mapping_reverse = tokenizers_mapping_reverse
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

            #next_tokens_id = torch.argmax(assist_model_logits, dim=-1)
            #self.ensemble_model_output_ids_queue.put(next_tokens_id)

            assist_model_logits = torch.nn.functional.softmax(assist_model_logits, dim=-1)

            tmp_outputs = [main_model_logits, assist_model_logits]
            #print(f"9g生成的token: {self.tokenizers[0].decode(torch.argmax(tmp_outputs[0]))}")
            #print(f"qwen生成的token: {self.tokenizers[1].decode(torch.argmax(tmp_outputs[1]))}")
            
            merged_token_ids = self.merge_and_convert_tokens(
            tmp_outputs,
            self.tokenizers,
            self.mapping_matrices,
            self.vocab_union,
            self.index_to_vocab,
            self.device_compute,
            self.ensemble_weight,
            self.tokenizers_mapping,
            self.tokenizers_mapping_reverse
            )
            output = torch.zeros_like(main_model_logits)
            #output[0][int(torch.argmax(tmp_outputs[0]))] = 1
            if len(merged_token_ids[0][0]) > 0:
                output[0][merged_token_ids[0][0][0]] = 1
            else:
                output[0][int(torch.argmax(tmp_outputs[0]))] = 1
            self.ensemble_model_output_ids_queue.put(merged_token_ids[1][0])

            return output.to(self.device).detach()

        else:
            main_model_logits = torch.nn.functional.softmax(scores, dim=-1)
            #print(f"9g生成的token: {self.tokenizers[0].decode(torch.argmax(main_model_logits))}")
            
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
        ensemble_weight,
        tokenizers_mapping,
        tokenizers_mapping_reverse
    ):
        eos_token_list = []
        eos_token_list.extend(["<|end_of_text|>", "<|endoftext|>", "<|im_end|>", "<|end|>"])

        merged_probs = torch.zeros((outputs[0].size(0), len(vocab_union)), device=device_compute)
        #print(outputs)
        #print(f"cpmbee生成的token: {tokenizers[0].decode(torch.argmax(outputs[0]))}")
        #print(f"qwen生成的token: {tokenizers[1].decode(torch.argmax(outputs[1]))}")

        # 如果qwen生成了eos_token, 那就终止生成.
        if (tokenizers[1].decode(torch.argmax(outputs[1])) in eos_token_list):
            max_tokens = tokenizers[1].decode(torch.argmax(outputs[1]))
            batch_token_ids = [[[tokenizers[0].eos_token_id]], [tokenizers[1].encode(max_tokens)]]
            self.main_model_only_flag = True
            return batch_token_ids
        
        # logit集成
        for i, (output, mapping_matrix, weight) in enumerate(zip(outputs, mapping_matrices, ensemble_weight)):
            #next_tokens_id = torch.argmax(output, dim=-1)
            #print(f"{i}: ",tokenizers[i].decode(next_tokens_id))
            transformed_probs = torch.sparse.mm(output.to('cpu', dtype=torch.float32), mapping_matrix.to('cpu')).to(device_compute)
            #print(f"{i}: ",index_to_vocab[int(torch.argmax(transformed_probs))])
            merged_probs += transformed_probs * weight
        
        
        while(1):
            batch_token_ids = [
            [] for _ in range(len(tokenizers))
            ]  
            max_tokens_id = int(torch.argmax(merged_probs))
            #print(f"最终：{index_to_vocab[max_tokens_id]}")
            '''
            for i, mapping in enumerate(tokenizers_mapping):
                batch_token_ids[i].append([k for k, v in mapping.items() if v == max_tokens_id])
            print(batch_token_ids)
            '''
            for i, mapping in enumerate(tokenizers_mapping_reverse):
                if max_tokens_id in mapping:  # 判断 max_tokens_id 是否是 mapping 的一个键
                    batch_token_ids[i].append([mapping[max_tokens_id][0]])
                else:
                    batch_token_ids[i].append([])  # 如果不存在，追加一个空列表
            
            if len(batch_token_ids[0][0]) == 0 or len(batch_token_ids[1][0]) == 0:
                merged_probs[0, max_tokens_id] = 0
            else:
                break

        #print(f"最终生成的token: {max_tokens}")
        #print(f"cpmbee的tokenid: {batch_token_ids[0]}, 对应的token: {tokenizers[0].decode(batch_token_ids[0][0])}")
        #print(f"qwen的tokenid: {batch_token_ids[1]}, 对应的token: {tokenizers[1].decode(batch_token_ids[1][0])}")
        return batch_token_ids
