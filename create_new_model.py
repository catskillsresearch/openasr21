import nemo.collections.asr as nemo_asr
from save_config import save_config

def create_new_model(cfg):
    model = nemo_asr.models.EncDecCTCModelBPE(cfg=cfg.model)
    model._wer.log_prediction = True
    cfg.catskills.model_fn = f"{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}.nemo"
    save_config(cfg)
    model.save_to(cfg.catskills.model_fn)
    return model, cfg
