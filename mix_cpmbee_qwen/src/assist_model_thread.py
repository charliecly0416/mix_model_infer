import threading

from transformers import LogitsProcessorList

from src.logits_processor.assist_model_logits_processor import AssistModelLogitsProcessor
import time

class AssistModelThread(threading.Thread):
    def __init__(self, model, model_tokenizer, assist_model_input, assist_model_score_queue, device, result_save_dir):
        self.model = model
        self.model_tokenizer = model_tokenizer
        self.model_input = assist_model_input
        self.model_scores_queue = assist_model_score_queue
        self.device = device
        self.result_save_dir = result_save_dir
        super().__init__()

    def run(self) -> None:
        # text = self.model_input['input']
        # prompt = self.model_input['prompt']
        # input = prompt + ": " + text
        # model_input_ids = self.model_tokenizer(input, return_tensors="pt",
        #                                        add_special_tokens=False).to(self.device)
        # print(model_input_ids)
        # endoftext_token_id = self.model_tokenizer.convert_tokens_to_ids('<|endoftext|>')

        # 如果最后一个 token 是 <|endoftext|>，则提前返回
        # if model_input_ids['input_ids'][0, -1].item() == endoftext_token_id:
        #     return
     
        # 使用贪心搜索一个token
        # assist_model_generation_kwargs = {
        #     "input_ids": model_input_ids,
        #     "max_new_tokens": 1,
        #     "do_sample": False,
        #     "num_beams": 1,
        #     "eos_token_id": self.model_tokenizer.eos_token_id,
        #     "bos_token_id": self.model_tokenizer.bos_token_id,
        #     # "pad_token_id": self.model_tokenizer.pad_token_id
        # }
        # 把生成的每个token的分数存储下来, 保存到队列中, 方便主模型进行读取
        assist_model_logits_processor_list = LogitsProcessorList()
        assist_model_logits_processor_list.append(
            AssistModelLogitsProcessor(self.model_scores_queue, self.result_save_dir))
        # assist_model_generate_ids = self.model.generate(**assist_model_generation_kwargs,
        #                                                 pad_token_id=self.model_tokenizer.eos_token_id,
        #                                                 logits_processor=assist_model_logits_processor_list)
        assist_model_generate_ids = self.model.generate(
                **self.model_input,
                do_sample=False,
                num_beams=1,
                eos_token_id=self.model_tokenizer.eos_token_id,
                bos_token_id=self.model_tokenizer.bos_token_id,
                pad_token_id=self.model_tokenizer.eos_token_id,
                max_new_tokens=1,
                min_length=1,
                # temperature=1.1,
                repetition_penalty=1.1,
                logits_processor=assist_model_logits_processor_list
        )     
        # print(self.model_tokenizer.decode(assist_model_generate_ids.tolist()[0]))
        # print(assist_model_generate_ids)
        # print(self.model_tokenizer.decode(assist_model_generate_ids.tolist()[0]))


