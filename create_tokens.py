import os
from save_config import save_config

def create_tokens(cfg):
    cfg.model.tokenizer.dir = f"{cfg.exp_manager.exp_dir}/tokenizer_{cfg.catskills.tokenizer}_{cfg.model.tokenizer.type}_v{cfg.catskills.vocab_size}/"
    os.system(f"rm -rf {cfg.model.tokenizer.dir}")
    os.system(f"rm -rf {cfg.exp_manager.exp_dir}/text_corpus")
    cmd = f"""python process_asr_text_tokenizer.py\
      --manifest="{cfg.catskills.tokenizer_manifest_fn}"\
      --data_root="{cfg.exp_manager.exp_dir}"\
      --vocab_size={cfg.catskills.vocab_size}\
      --tokenizer="{cfg.catskills.tokenizer}"\
      --{cfg.catskills.lowercase}\
      --spe_type="{cfg.model.tokenizer.type}"\
      --log"""
    os.system(cmd)
    save_config(cfg)
    return cfg
