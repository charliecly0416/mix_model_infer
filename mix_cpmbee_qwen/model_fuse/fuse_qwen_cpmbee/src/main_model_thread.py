import json
import os
import threading

from transformers import LogitsProcessorList, TextStreamer
from src.main_model_logits_processor import MainModel_Logits_Processor
import time

class MainModelThread(threading.Thread):
    def __init__(self, main_model, tokenizers, information_dict, 
                 ensemble_model_output_ids_queue,
                 vocab_union, index_to_vocab,
                 assist_model_score_queue, mapping_matrices, device, device_compute, isTest, final_output_queue, early_stop_string_list=None):
        self.model = main_model
        self.tokenizers = tokenizers
        self.information_dict = information_dict
        self.model_streamer = TextStreamer(self.tokenizers[0])
        self.ensemble_model_output_ids_queue = ensemble_model_output_ids_queue
        self.assist_model_score_queue = assist_model_score_queue
        self.mapping_matrices = mapping_matrices
        self.device = device
        self.device_compute = device_compute
        self.early_stop_string_list = early_stop_string_list
        self.vocab_union = vocab_union
        self.index_to_vocab = index_to_vocab
        self.isTest = isTest
        self.final_output_queue = final_output_queue
        super().__init__()

    def run(self) -> None:
        main_model_logits_processor_list = LogitsProcessorList()
        # 传递其他参数
        additional_kwargs = {
            "ensemble_weight": self.information_dict['ensemble_weight'],
            "ensemble_model_output_ids_queue": self.ensemble_model_output_ids_queue,
            "assist_model_score_queue": self.assist_model_score_queue,
            "mapping_matrices": self.mapping_matrices,
            "tokenizers": self.tokenizers,
            "device": self.device,    
            "device_compute": self.device_compute,
            "early_stop_string_list": self.early_stop_string_list,
            "vocab_union": self.vocab_union,
            "index_to_vocab": self.index_to_vocab,
        }
        # 创建对象
        logits_processor_instance = MainModel_Logits_Processor(**additional_kwargs)
        main_model_logits_processor_list.append(logits_processor_instance)

        main_model_input = self.information_dict['main_model_input']
        max_new_tokens = self.information_dict['max_new_tokens']

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "eos_token_id": self.tokenizers[0].eos_token_id,
            "bos_token_id": self.tokenizers[0].bos_token_id, 
            "data_list": main_model_input,
            "tokenizer": self.tokenizers[0],
            "repetition_penalty": 1.1,
            "min_length": 100,
            "temperature": 1.1
        }        
        # 计时
        res = self.model.generate(**generation_kwargs, pad_token_id=self.tokenizers[0].eos_token_id,
                                           logits_processor=main_model_logits_processor_list)
        self.ensemble_model_output_ids_queue.put(self.tokenizers[1].encode("<|endoftext|>"))
        if not self.isTest:
            # print(res)
            self.final_output_queue.put(res)
