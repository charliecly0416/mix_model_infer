from transformers import LogitsProcessor
import torch
import queue
from transformers.generation.utils import *

class MainModel_Logits_Processor(LogitsProcessor):
    def __init__(self, ensemble_weight, assist_result_queue, fusion_result_queue, mapping_matrices, tokenizers, device, device_compute,
                 vocab_union, index_to_vocab, tokenizers_mapping, tokenizers_mapping_reverse, assist_eos_list, early_stop_string_list=None):
        self.assist_result_queue = assist_result_queue
        self.fusion_result_queue = fusion_result_queue
        self.ensemble_weight = ensemble_weight
        self.mapping_matrices = mapping_matrices
        self.tokenizers = tokenizers
        self.device = device
        self.device_compute = device_compute
        self.early_stop_string_list = early_stop_string_list
        self.vocab_union = vocab_union
        self.index_to_vocab = index_to_vocab
        self.tokenizers_mapping = tokenizers_mapping
        self.tokenizers_mapping_reverse = tokenizers_mapping_reverse
        self.assist_eos_list = assist_eos_list
        self.main_model_only_flag = False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self.main_model_only_flag:
            try:
                assist_model_logits = self.assist_result_queue.get(block=True, timeout=1)
            except queue.Empty:
                assist_model_logits = []
                self.main_model_only_flag = True    

        assist_model_logits = torch.nn.functional.softmax(assist_model_logits, dim=-1)
        if torch.argmax(assist_model_logits, dim=-1) in self.assist_eos_list:
            self.main_model_only_flag = True
        
        if self.early_stop_string_list is not None:
            for early_stop_string in self.early_stop_string_list:
                early_stop_token = self.tokenizers[0](early_stop_string, return_tensors="pt", 
                                                      add_special_tokens=False).input_ids.tolist()[0]
                last_token_count = len(early_stop_token)
                last_token_ids = input_ids.tolist()[0][-last_token_count:]
                if last_token_ids == early_stop_token:
                    scores[:, self.tokenizers[0].eos_token_id] = float('inf')
                    self.main_model_only_flag = True

        if not self.main_model_only_flag:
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
                self.ensemble_weight,
                self.tokenizers_mapping,
                self.tokenizers_mapping_reverse
            )
            outputs = []
            logits_list = [main_model_logits, assist_model_logits]
            token_ids_list = [merged_token_ids[0][0], merged_token_ids[1][0]]

            for i in range(2):  # 遍历两个模型的 logits 和 token_ids
                output = torch.zeros_like(logits_list[i])
                if len(token_ids_list[i]) > 0:
                    output[0][token_ids_list[i][0]] = 1
                else:
                    output[0][int(torch.argmax(tmp_outputs[i]))] = 1
                outputs.append(output)

            self.fusion_result_queue.put(outputs[1])
            return outputs[0].to(self.device).detach()

        else:
            #main_model_logits = torch.nn.functional.softmax(scores, dim=-1)
            #next_tokens_id = torch.argmax(scores, dim=-1)
            #self.fusion_result_queue.put(next_tokens_id)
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
        
        import time
        start = time.perf_counter()
        # logit集成
        for i, (output, mapping_matrix, weight) in enumerate(zip(outputs, mapping_matrices, ensemble_weight)):
            #next_tokens_id = torch.argmax(output, dim=-1)
            #print(f"{i}: ",tokenizers[i].decode(next_tokens_id))
            transformed_probs = torch.sparse.mm(output.to('cpu', dtype=torch.float32), mapping_matrix.to('cpu')).to(device_compute)
            #print(f"{i}: ",index_to_vocab[int(torch.argmax(transformed_probs))])
            merged_probs += transformed_probs * weight
        print(f"matirix time: {time.perf_counter() - start}")
        
        while(1):
            batch_token_ids = [
            [] for _ in range(len(tokenizers))
            ]  
            max_tokens_id = int(torch.argmax(merged_probs))
            #print(f"最终：{index_to_vocab[max_tokens_id]}")
            '''
            for i, mapping in enumerate(tokenizers_mapping):
                batch_token_ids[i].append([k for k, v in mapping.items() if v == max_tokens_id])
            '''
            for i, mapping in enumerate(tokenizers_mapping_reverse):
                batch_token_ids[i].append([mapping[max_tokens_id]])
            if len(batch_token_ids[0][0]) == 0 or len(batch_token_ids[1][0]) == 0:
                merged_probs[0, max_tokens_id] = 0
            else:
                break
        

        #print(f"最终生成的token: {max_tokens}")
        #print(f"cpmbee的tokenid: {batch_token_ids[0]}, 对应的token: {tokenizers[0].decode(batch_token_ids[0][0])}")
        #print(f"qwen的tokenid: {batch_token_ids[1]}, 对应的token: {tokenizers[1].decode(batch_token_ids[1][0])}")
        return batch_token_ids
