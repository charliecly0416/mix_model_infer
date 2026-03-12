from transformers import LogitsProcessor
import torch
import queue

class AssistModelLogitsProcessor(LogitsProcessor):
    def __init__(self, fusion_result_queue, assist_result_queue, assist_eos_list):
        # 存储主模型的融合结果
        self.fusion_result_queue = fusion_result_queue
        self.assist_result_queue = assist_result_queue
        self.assist_eos_list = assist_eos_list
        super().__init__()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # 从队列中获取主模型的融合结果
        self.assist_result_queue.put(scores)
        try:
            fusion_result = self.fusion_result_queue.get(block=True, timeout=1)
        except queue.Empty:
            fusion_result = scores  # 如果队列为空，返回原始 scores
        
        if fusion_result != "STOP":
            return fusion_result
        else:
            scores[:] = float("-inf")  # 将所有 logits 设置为 -inf
            scores[:, self.assist_eos_list[0][0]] = 0  # 只保留 EOS token 的概率
            return scores