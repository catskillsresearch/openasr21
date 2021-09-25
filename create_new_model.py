import nemo.collections.asr as nemo_asr

def create_new_model(cfg):
    model = nemo_asr.models.EncDecCTCModelBPE(cfg=cfg.model)
    model._wer.log_prediction = True
    cfg.catskills.model_fn = f"{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}-lesson_0.nemo"
    model.save_to(cfg.catskills.model_fn)
    return model, cfg
