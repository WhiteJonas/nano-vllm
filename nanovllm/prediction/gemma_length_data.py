"""Shared Gemma-IT training/inference formatting; no model or torch imports."""
INSTRUCTION = (
    'Predict the total number of tokens that Qwen3-8B would generate when '
    'responding to the request below, including its thinking process and final '
    'answer. Do not answer the request. Output only a nonnegative decimal integer.\n\n'
    'Request:\n'
)


def messages(prompt):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('prompt must be nonempty text')
    # Prevent template control tokens embedded in dataset text from creating turns.
    if any(marker in prompt for marker in ('<bos>', '<eos>', '<start_of_turn>', '<end_of_turn>')):
        raise ValueError('prompt contains Gemma conversation control tokens')
    return [{'role': 'user', 'content': INSTRUCTION + prompt}]


def inference_ids(tokenizer, prompt):
    text = tokenizer.apply_chat_template(messages(prompt), tokenize=False,
                                         add_generation_prompt=True)
    return tokenizer(text, add_special_tokens=False)['input_ids']


def stop_ids(tokenizer):
    turn = tokenizer.convert_tokens_to_ids('<end_of_turn>')
    if turn is None or turn == tokenizer.unk_token_id:
        raise ValueError('Gemma end_of_turn token missing')
    return list(dict.fromkeys([turn] + ([tokenizer.eos_token_id]
                                      if tokenizer.eos_token_id is not None else [])))


def training_example(tokenizer, prompt, target, max_length=None):
    if type(target) is not int or target < 0:
        raise ValueError('target must be a nonnegative integer')
    prefix = inference_ids(tokenizer, prompt)
    text = tokenizer.apply_chat_template(
        messages(prompt) + [{'role': 'assistant', 'content': str(target)}],
        tokenize=False, add_generation_prompt=False)
    full = tokenizer(text, add_special_tokens=False)['input_ids']
    if full[:len(prefix)] != prefix:
        raise ValueError('training prefix differs from inference prefix')
    end_turn = stop_ids(tokenizer)[0]
    end = full.index(end_turn, len(prefix))
    if tokenizer.decode(full[len(prefix):end], skip_special_tokens=False) != str(target):
        raise ValueError('answer tokenization does not round-trip')
    ids = full[:end + 1]  # Drop the template newline after the terminal turn token.
    if max_length is not None and len(ids) > max_length:
        raise ValueError('example exceeds max_length; no silent truncation')
    return {'input_ids': ids, 'attention_mask': [1] * len(ids),
            'labels': [-100] * len(prefix) + ids[len(prefix):]}


def collate_lists(examples, pad_token_id):
    """CPU list collator; training wrapper can convert each result to torch.long."""
    if not examples or pad_token_id is None:
        raise ValueError('nonempty examples and native pad token required')
    length = max(len(e['input_ids']) for e in examples)
    return {key: [e[key] + [pad] * (length-len(e[key])) for e in examples]
            for key, pad in [('input_ids', pad_token_id), ('attention_mask', 0), ('labels', -100)]}
