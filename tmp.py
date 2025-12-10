import tiktoken

encoding = tiktoken.get_encoding("o200k_base")
tokens = encoding.encode('xin chào')
token_count = len(tokens)
print(token_count)