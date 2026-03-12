import threading

from transformers import LogitsProcessorList

from src.assist_model_logits_processor import AssistModelLogitsProcessor
import time
import torch_npu

class AssistModelThread(threading.Thread):
    def __init__(self, model, model_tokenizer, assist_model_input, assist_model_score_queue, device):
        self.model = model
        self.model_tokenizer = model_tokenizer
        self.model_input = assist_model_input
        self.model_scores_queue = assist_model_score_queue
        self.device = device
        super().__init__()

    def run(self) -> None:
        # 把生成的每个token的分数存储下来, 保存到队列中, 方便主模型进行读取
        assist_model_logits_processor_list = LogitsProcessorList()
        assist_model_logits_processor_list.append(
            AssistModelLogitsProcessor(self.model_scores_queue))

        assist_model_generate_ids = self.model.generate(
                **self.model_input,
                do_sample=False,
                num_beams=1,
                max_new_tokens=1,
                min_length=1,
                repetition_penalty=1.1,
                logits_processor=assist_model_logits_processor_list
            )      


