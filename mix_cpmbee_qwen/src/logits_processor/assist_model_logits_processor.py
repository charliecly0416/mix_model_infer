import torch
from transformers import LogitsProcessor

class AssistModelLogitsProcessor(LogitsProcessor):
    def __init__(self, assist_logits_queue, assist_result_file_path):
        # 存储每次生成的token的分数
        self.assist_logits_queue = assist_logits_queue
        self.assist_result_file_path = assist_result_file_path
        super().__init__()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor)->torch.FloatTensor:
        if self.assist_logits_queue.empty():
            self.assist_logits_queue.put(scores)
        return scores
    