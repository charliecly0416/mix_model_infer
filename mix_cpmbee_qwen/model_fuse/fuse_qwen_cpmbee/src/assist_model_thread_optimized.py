import threading
from transformers import LogitsProcessorList
import torch_npu
from src.assist_model_logits_processor_optimized import AssistModelLogitsProcessor

class AssistModelThread(threading.Thread):
    def __init__(self, model, model_tokenizer, assist_model_input, fusion_result_queue, assist_result_queue, max_new_tokens, assist_eos_list, device):
        self.model = model
        self.model_tokenizer = model_tokenizer
        self.model_input = assist_model_input
        self.fusion_result_queue = fusion_result_queue
        self.assist_result_queue = assist_result_queue
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.assist_eos_list = assist_eos_list
        super().__init__()

    def run(self) -> None:
        # 构造 logits processor 并将共享队列传入
        assist_model_logits_processor_list = LogitsProcessorList()
        assist_model_logits_processor_list.append(
            AssistModelLogitsProcessor(self.fusion_result_queue, self.assist_result_queue, self.assist_eos_list)
        )

        # 辅助模型生成逻辑

        self.model.generate(
            **self.model_input,
            do_sample=False,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=1.1,
            logits_processor=assist_model_logits_processor_list
        )
