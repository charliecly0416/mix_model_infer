from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import torch_npu
import time  # 用于计时

# 示例问题：问答任务
questions = [
    "The president of the United States is"
]

# 加载模型和分词器
model_name_1 = "./9G7B_MHA/"
model_name_2 = "./Qwen-7B-Chat/"
tokenizers = []
tokenizers.append(AutoTokenizer.from_pretrained(model_name_1, padding_side='left', truncation_side='left', trust_remote_code=True))
tokenizers.append(AutoTokenizer.from_pretrained(model_name_2, padding_side='left', truncation_side='left', trust_remote_code=True))
# Initialize a set to store all tokens
vocab_union = set()
# Initialize a list to store the mappings for each tokenizer
tokenizers_mapping = []

# Process each tokenizer separately
for tokenizer in tokenizers:
    vocab = tokenizer.get_vocab()
    token_set = set()
    mapping = {}

    # 自动检测词表中 token 的类型（str 或 bytes）
    sample_token = next(iter(vocab.keys()))  # 获取词表中的第一个 token
    is_str_type = isinstance(sample_token, str)  # 判断类型是否是字符串（str）

    # 统计前缀类型
    if is_str_type:
        g_prefix_count = sum(token.startswith("Ġ") for token in vocab)
        u_prefix_count = sum(token.startswith("▁") for token in vocab)
    else:
        g_prefix_count = sum(token.startswith("Ġ".encode('utf-8')) for token in vocab)
        u_prefix_count = sum(token.startswith("▁".encode('utf-8')) for token in vocab)

        # 根据前缀类型处理 token
    if g_prefix_count >= u_prefix_count:
        # Handle tokens starting with 'Ġ'
        for token, token_id in vocab.items():
            if is_str_type:
                processed_token = token.replace("Ġ", " ").replace("Ċ", "\n")
            else:
                # 对字节类型的 token 进行解码并替换
                processed_token = token.decode('utf-8', errors='replace').replace('�', ' ').replace("Ġ", " ").replace("Ċ", "\n")
            token_set.add(processed_token)
            mapping[token_id] = processed_token
    else:
        # Handle tokens starting with '▁'
        for token, token_id in vocab.items():
            if is_str_type:
                if token.startswith("▁"):
                    processed_token = token.replace("▁", " ")
                else:
                    processed_token = token
            else:
                if token.startswith("▁".encode('utf-8')):
                    processed_token = token.replace("▁".encode('utf-8'), " ".encode('utf-8')).decode('utf-8', errors='replace')
                else:
                    processed_token = token.decode('utf-8', errors='replace')
            token_set.add(processed_token)
            mapping[token_id] = processed_token

    # Update the union of vocabularies and the tokenizer mappings
    vocab_union = vocab_union.union(token_set)
    tokenizers_mapping.append(mapping)

# Generate a mapping for each token in the union to a unique index
vocab_to_index = {token: i for i, token in enumerate(vocab_union)}

# Convert vocab_to_index to index_to_vocab
index_to_vocab = {index: token for token, index in vocab_to_index.items()}

# Update the mappings for each tokenizer to map to the index in the unified vocab
for mapping in tokenizers_mapping:
    print(mapping)
    for token_id, token in mapping.items():
        mapping[token_id] = vocab_to_index[token]

vocab = tokenizers[0].get_vocab()
print(vocab['重磅'])
print(index_to_vocab[tokenizers_mapping[0][vocab['重磅']]])

