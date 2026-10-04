def decode_tokens_with_counts(token_ids, tokenizer):
    if not token_ids:
        return ""
    tokens = []
    for token_id in token_ids:
        try:
            token = tokenizer.decode([token_id], skip_special_tokens=False)
            tokens.append((token_id, token))
        except:
            tokens.append((token_id, f"<UNK_{token_id}>"))
    result = []
    current_token = None
    current_count = 0
    for token_id, token_str in tokens:
        if current_token is None:
            current_token = (token_id, token_str)
            current_count = 1
        elif current_token[0] == token_id:
            current_count += 1
        else:
            if current_count == 1:
                result.append(current_token[1])
            else:
                result.append(f"{current_token[1]}x{current_count}")
            current_token = (token_id, token_str)
            current_count = 1
    if current_token is not None:
        if current_count == 1:
            result.append(current_token[1])
        else:
            result.append(f"{current_token[1]}x{current_count}")
    return result
