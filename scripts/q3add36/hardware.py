import torch
def configure():
    import transformers.integrations.sdpa_attention as sdpa
    sdpa.use_gqa_in_sdpa=lambda *args,**kwargs:False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(False)
    if hasattr(torch.backends.cuda,'enable_cudnn_sdp'):torch.backends.cuda.enable_cudnn_sdp(False)
def load_base(rank):
    from transformers import AutoConfig,AutoModelForCausalLM
    from protocol import MODEL
    configure()
    cfg=AutoConfig.from_pretrained(str(MODEL),local_files_only=True)
    cfg.rope_scaling={"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768};cfg.max_position_embeddings=131072
    return AutoModelForCausalLM.from_pretrained(str(MODEL),config=cfg,torch_dtype=torch.float16,device_map={'':rank},local_files_only=True,attn_implementation='sdpa')
