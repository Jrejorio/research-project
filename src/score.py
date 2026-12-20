from transformers import AutoModelForCausalLM, AutoTokenizer

def build_messages(instruction, review):
    messages = [
    {"role": "system", "content": instruction},
    {"role": "user", "content": review}
    ]
    return messages

def render_prompt(tokenizer, messages):
    text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
    )
    return text

def label_token_ids(tokenizer, instruction, review):
    messages = build_messages(instruction, review)
    text_ids = tokenizer.encode(render_prompt(tokenizer, messages), add_special_tokens=False)
    p_ids = tokenizer.encode(render_prompt(tokenizer, messages)+"positive", add_special_tokens=False)
    n_ids = tokenizer.encode(render_prompt(tokenizer, messages)+"negative", add_special_tokens=False)
    k = len(text_ids)
    p_ids = p_ids[k:]
    n_ids = n_ids[k:]
    if (len(p_ids) > 1) | (len(n_ids) > 1):
        raise ValueError("a label isn't a single token")
    elif p_ids[0] == n_ids[0]:
        raise ValueError("both labels are the same")
    return p_ids[0], n_ids[0]

def load_model(name, device, dtype):
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=dtype,
        device_map=device
    )
    tokenizer = AutoTokenizer.from_pretrained(name)
    p_id, n_id = label_token_ids(tokenizer, instruction, revi)
    return model, tokenizer

"""
def score_batch(model, tokenizer, prompts, label_ids):
    model_inputs = tokenizer([prompts], return_tensors="pt").to(model.device)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
    )
    generated_ids = [
    output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

def predict(logp_pos, logp_neg):
"""


