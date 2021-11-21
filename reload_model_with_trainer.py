import nemo.collections.asr as nemo_asr
from create_trainer import create_trainer
from omegaconf import open_dict
from praml import praml

def reload_model_with_trainer(cfg, L):
    trainer = create_trainer(cfg, L)
    trainer.max_epochs = L.max_epochs
    model = nemo_asr.models.EncDecCTCModelBPE.restore_from(cfg.catskills.model_fn)
    model._wer.log_prediction = L.log_prediction
    with open_dict(model.cfg):
        model.cfg.optim = L.optim
        model.cfg.train_ds.batch_size = L.batch_size
        model.cfg.train_ds.max_duration = L.manifest.max_duration
        model.cfg.train_ds.manifest_filepath = L.train_manifest_filepath
        model.cfg.train_ds.num_workers = L.num_workers
        model.cfg.train_ds.pin_memory = True
        model.cfg.train_ds.use_start_end_token = True
        model.cfg.validation_ds.batch_size = L.batch_size
        model.cfg.validation_ds.num_workers = L.num_workers
        model.cfg.validation_ds.pin_memory = True
        model.cfg.validation_ds.use_start_end_token = True
        model.cfg.validation_ds.manifest_filepath = L.validation_manifest_filepath
        model.cfg.spec_augment = L.spec_augment
        
    model.set_trainer(trainer)
    model.setup_training_data(model.cfg.train_ds)
    model.setup_multiple_validation_data(model.cfg.validation_ds)

    return model, trainer
