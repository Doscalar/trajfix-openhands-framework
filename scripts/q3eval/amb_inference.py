"""Direct Qwen3 HF inference for AMB students, independent of the old private GGUF build."""
from eval_common import BASE, CONTEXT, private_path, sha
from protocol import normalize_messages


def transformer(config):
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from hardware import load_base

    binding = config["binding"]
    model = load_base(0)
    if config["checkpoint"]:
        ck = private_path(config["checkpoint"])
        if (sha(ck/"adapter_model.safetensors")!=binding["adapter_sha256"] or
                sha(ck/"adapter_config.json")!=binding["adapter_config_sha256"]):
            raise ValueError("Adapter changed after binding")
        model = PeftModel.from_pretrained(model,str(ck),is_trainable=False)
    elif binding["arm"]!="A":
        raise ValueError("Trained arm requires an adapter")
    model.eval()
    tok = AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)

    @torch.inference_mode()
    def complete(item):
        ids = tok.apply_chat_template(normalize_messages(item["messages"]), tools=item["tools"],
                                      add_generation_prompt=True, enable_thinking=True, tokenize=True)
        if len(ids)>=CONTEXT:
            return {"stop":"context_limit"}
        x = torch.tensor([ids],dtype=torch.long,device=model.device)
        torch.manual_seed(item["seed"])
        out = model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=True,temperature=1.,
                             top_p=.95,top_k=0,max_new_tokens=min(32768,CONTEXT-len(ids)),
                             use_cache=True,pad_token_id=tok.eos_token_id)
        result = out[0,len(ids):].tolist()
        if result and result[-1]==tok.eos_token_id:
            result.pop()
        return {"raw":tok.decode(result,skip_special_tokens=False)}
    return complete
