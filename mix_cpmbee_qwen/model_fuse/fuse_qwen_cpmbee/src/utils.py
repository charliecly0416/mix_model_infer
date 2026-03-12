import re
def extract_model_name(path):
    match = re.search(r'/([^/_]+?)[-_](\d+(?:_\d+)?[Bb])', path)
    if match:
        return match.group(1)
    return None


def extract_model_size(path):
    # 匹配模型大小，支持 `-` 或 `_` 作为分隔符
    match = re.search(r'/([^/_]+?)[-_]?\d+(?:_\d+)?[Bb]', path)
    if match:
        return match.group(1)  # 返回模型大小部分
    return None