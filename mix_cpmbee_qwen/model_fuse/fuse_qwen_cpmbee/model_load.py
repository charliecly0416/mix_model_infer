from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer, AutoModelForSeq2SeqLM
import torch

def load_model(model_path, device):
    # print("device: ", device)
    model = AutoModelForCausalLM.from_pretrained(model_path,
                                                device_map=device,
                                                 torch_dtype=torch.float16, trust_remote_code=True)
    # model = model.to(device)
    model = model.eval()
    tokenizer = load_tokenizer(model_path)
    # tokenizer.pad_token = tokenizer.eos_token
    streamer = TextStreamer(tokenizer)
    return model, tokenizer, streamer


def load_model_only(model_path, device):
    # device_map 不一定适用于npu
    model = AutoModelForCausalLM.from_pretrained(model_path,
                                                 device_map=device,
                                                 torch_dtype=torch.float16, trust_remote_code=True)
    model = model.eval()
    return model


def load_model_nllb(model_path, device):
    # tokenizer = AutoTokenizer.from_pretrained(model_path, use_auth_token=True, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, use_auth_token=True, device_map=device,
                                                  torch_dtype=torch.float16, trust_remote_code=True)

    # model = AutoModelForCausalLM.from_pretrained(model_path,
    #                                              device_map=device,
    #                                              torch_dtype="auto", trust_remote_code=True)
    model = model.eval()
    return model


def load_tokenizer(main_model_path):
    tokenizer = AutoTokenizer.from_pretrained(main_model_path, padding_side='left', truncation_side='left',
                                              trust_remote_code=True)

    return tokenizer


def load_tokenizer_by_remote(main_model_path):
    tokenizer = AutoTokenizer.from_pretrained(main_model_path, padding_side='left', truncation_side='left',
                                              trust_remote_code=True)

    return tokenizer

    # if tokenizer.pad_token_id is None:
    #     if tokenizer.eos_token_id is not None:
    #         tokenizer.pad_token_id = tokenizer.eos_token_id
    #     else:
    #         tokenizer.pad_token_id = 0

'''
def get_vocab_union_and_mapping(tokenizers):
    # Initialize a set to store all tokens
    vocab_union = set()
    # Initialize a list to store the mappings for each tokenizer
    tokenizers_mapping = []

    # Process each tokenizer separately
    for i in range(2):
        tokenizer = tokenizers[i]
        # 第一个是cpmbee, 第二个是qwen
        isstr = 1 - i
        vocab = tokenizer.get_vocab()
        token_set = set()
        mapping = {}

        # 对于cpmbee采用str, 对于qwen采用bytes
        if isstr:
            g_prefix_count = sum(token.startswith("Ġ") for token in vocab)
            u_prefix_count = sum(token.startswith("▁") for token in vocab)
        else:
            g_prefix_count = sum(token.startswith("Ġ".encode('utf-8')) for token in vocab)
            u_prefix_count = sum(token.startswith("▁".encode('utf-8')) for token in vocab)

        # Process tokens based on prefix type
        if g_prefix_count >= u_prefix_count:
            # Handle tokens starting with 'Ġ'
            for token, token_id in vocab.items():
                if isstr:
                    processed_token = token.replace("Ġ", " ").replace("Ċ", "\n")
                else:
                    # processed_token = token.replace("Ġ".encode('utf-8'), " ".encode('utf-8')).replace("Ċ".encode('utf-8'), "\n".encode('utf-8'))
                    # 对utf-8解码
                    processed_token = token.decode('utf-8', errors='replace').replace('�', ' ').replace("Ġ", " ").replace("Ċ", "\n")                    

                token_set.add(processed_token)
                mapping[token_id] = processed_token
        else:
            # Handle tokens starting with '▁'
            for token, token_id in vocab.items():
                if token.startswith("▁".encode('utf-8')):
                    processed_token = token.replace("▁".encode('utf-8'), " ".encode('utf-8'))
                else:
                    # For tokens without '▁', use the decode method
                    processed_token = token  # tokenizer.decode([token_id])
                token_set.add(processed_token)
                mapping[token_id] = processed_token

        # len(vocab_union) = 238224
        # len(tokenizers_mapping[0]) = 86583
        # len(tokenizers_mapping[1]) = 151643

        # 将qwen从字节改成字符串之后
        # len(vocab_union) = 176755
        # len(tokenizers_mapping[0]) = 86583
        # len(tokenizers_mapping[1]) = 151643

        vocab_union = vocab_union.union(token_set)      # 因为有些token被转换为特殊符号
        tokenizers_mapping.append(mapping)

    # Generate a mapping for each token in the union to a unique index, 要把token统一转换成 byte 或者 str
    vocab_to_index = {token: i for i, token in enumerate(vocab_union)}

    # Convert vocab_to_index to index_to_vocab
    index_to_vocab = {index: token for token, index in vocab_to_index.items()}

    # qwen用的是字节类型, cpmbee用的是字符串类型, 这就导致联合词表特别大, 后面看看能不能将词表变小
    for tokenizer, mapping in zip(
        tokenizers, tokenizers_mapping
    ):
        # Update the mappings for each tokenizer to map to the index in the unified vocab
        for token_id, token in mapping.items():
            mapping[token_id] = vocab_to_index[token]

    return vocab_union, tokenizers_mapping, index_to_vocab
'''

def get_vocab_union_and_mapping(tokenizers):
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
        for token_id, token in mapping.items():
            mapping[token_id] = vocab_to_index[token]

    # vocab_union: 联合词表  ("词1", "词2", "词3", ...)
    # tokenizers_mapping: 同一单词原本词表id到联合词表id  [{词表1id: 联合词表id}, {词表2id: 联合词表id}]
    # index_to_vocab: 联合词表id到联合词表对应单词  {联合词表id1: 单词1, 联合词表id2: 单词2}
    return vocab_union, tokenizers_mapping, index_to_vocab


def create_mapping_matrix(mapping, union_vocab_size, model_vocab_size, device, global_vocab_size):
    """
    Creates a sparse tensor mapping matrix for vocabulary translation.
    
    Args:
    - mapping (dict): Maps model token IDs to unified vocabulary indexes.
    - union_vocab_size (int): Size of the unified vocabulary.
    - model_vocab_size (int): Size of the model's vocabulary.
    
    Returns:
    - torch.sparse_coo_tensor: Sparse tensor in COO format with shape [model_vocab_size, union_vocab_size].
                               Each non-zero element (i, j) indicates a mapping from the i-th token in the
                               model's vocabulary to the j-th token in the unified vocabulary.
    """

    if model_vocab_size == 151646 or model_vocab_size == 151643:
        model_vocab_size = global_vocab_size

    indices = []  # Store the coordinates of non-zero elements
    values = []  # Non-zero values, typically 1 for a mapping matrix

    for model_token_id, unified_token_index in mapping.items():
        indices.append([model_token_id, unified_token_index])  # (rows, cols)
        values.append(1.0)

    # Convert to a tensor suitable for COO format, 需要统一改写成字符串的形式
    indices = torch.tensor(
        indices, dtype=torch.long
    ).t()  # Transpose to meet (rows, cols)
    values = torch.tensor(values, dtype=torch.float)

    # Create a sparse tensor
    size = torch.Size([model_vocab_size, union_vocab_size])
    mapping_matrix = torch.sparse_coo_tensor(indices, values, size, device=device)

    # mapping_matrix: vocab_size*union_vocab_size的系数矩阵，作为映射使用
    return mapping_matrix
