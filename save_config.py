from omegaconf import OmegaConf

def save_config(cfg):
    with open(cfg.catskills.config_fn, 'w', encoding='utf-8') as f:
        OmegaConf.save(config=cfg, f=f)
        print('saved', cfg.catskills.config_fn)
