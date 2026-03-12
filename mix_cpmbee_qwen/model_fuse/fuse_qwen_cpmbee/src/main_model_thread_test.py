import threading
from transformers import LogitsProcessorList

from src.main_model_logits_processor_test import MainModel_Logits_Processor

class MainModelThread(threading.Thread):
    def __init__(self, main_model, tokenizers, information_dict, 
                 ensemble_model_output_ids_queue,
                 vocab_union, index_to_vocab, tokenizers_mapping_reverse,
                 assist_model_score_queue, mapping_matrices, device, device_compute, isTest, final_output_queue, tokenizers_mapping, early_stop_string_list=None):
        self.model = main_model
        self.tokenizers = tokenizers
        self.information_dict = information_dict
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
        self.tokenizers_mapping = tokenizers_mapping
        self.tokenizers_mapping_reverse = tokenizers_mapping_reverse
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
            "tokenizers_mapping": self.tokenizers_mapping,
            "tokenizers_mapping_reverse": self.tokenizers_mapping_reverse
        }
        # 创建对象
        logits_processor_instance = MainModel_Logits_Processor(**additional_kwargs)
        main_model_logits_processor_list.append(logits_processor_instance)

        main_model_input = self.information_dict['main_model_input']
        max_new_tokens = self.information_dict['max_new_tokens']

        input_ids = self.tokenizers[0](main_model_input["input"], return_tensors="pt").input_ids.to(self.device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "eos_token_id": self.tokenizers[0].eos_token_id,
            "bos_token_id": self.tokenizers[0].bos_token_id,
            "repetition_penalty": 1.1,
            "min_length": 100,
            "temperature": 1.1
        }        
        res = self.model.generate(input_ids=input_ids, pad_token_id=self.tokenizers[0].eos_token_id,
                                  logits_processor=main_model_logits_processor_list, **generation_kwargs)
        self.ensemble_model_output_ids_queue.put(self.tokenizers[1].encode("<|endoftext|>"))
        if not self.isTest:
            self.final_output_queue.put(self.tokenizers[0].decode(res[0], skip_special_tokens=True))