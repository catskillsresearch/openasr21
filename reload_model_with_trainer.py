import nemo.collections.asr as nemo_asr
from fixup_training_cfg import fixup_training_cfg
from create_trainer import create_trainer

def reload_model_with_trainer(cfg):
    trainer = create_trainer(cfg)
    model = nemo_asr.models.EncDecCTCModelBPE.restore_from(cfg.catskills.model_fn)
    fixup_training_cfg(model)
    model._wer.log_prediction = False
    model.set_trainer(trainer)
    model.setup_training_data(model.cfg.train_ds)
    model.setup_multiple_validation_data(model.cfg.validation_ds)

    return model, trainer
