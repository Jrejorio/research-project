from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np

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

def load_model(name, device, dtype, instruction, review):
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=dtype,
    )
    model.to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(name)
    tokenizer.padding_side = "left"
    p_id, n_id = label_token_ids(tokenizer, instruction, review)
    return model, tokenizer, [p_id, n_id]

def score_batch(model, tokenizer, prompts, label_ids):
    with torch.inference_mode():
        model_inputs = tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True).to(model.device)
        out = model(**model_inputs)
        output_ids = torch.log_softmax(out.logits[:, -1, :].float(), dim=1)
        logp_pos, logp_neg = output_ids[:, label_ids[0]], output_ids[:, label_ids[1]]
    return logp_pos.cpu().numpy(), logp_neg.cpu().numpy()

def predict(logp_pos, logp_neg):
    classes = np.zeros(logp_pos.shape, dtype=int)
    classes[logp_pos > logp_neg] = 1  
    return classes


