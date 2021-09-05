from omegaconf import OmegaConf
from reload_model_with_trainer import reload_model_with_trainer
from training_manifest import training_manifest
from praml import praml
from save_config import save_config
from evaluate_wer import evaluate_wer
import warnings
warnings.filterwarnings('ignore')

def lesson(n, max_words, max_seconds, batch_size):
    cfg = OmegaConf.load(f'../experiments/farsi/2021-09-04_010/farsi-EncDecCTCModelBPE-spe-bpe-1024-lesson_{n}.yaml')
    cfg.catskills.training_sample.max_words = max_words
    cfg.catskills.training_sample.max_seconds = max_seconds

    cfg.model.train_ds.max_duration = max_seconds
    cfg.model.train_ds.batch_size = batch_size
    cfg.model.validation_ds.batch_size = batch_size

    cfg = training_manifest(cfg, 
                            cfg.catskills.training_sample.max_words, 
                            cfg.catskills.training_sample.max_seconds, 
                            cfg.catskills.training_sample.n_train, 
                            cfg.catskills.training_sample.n_validation)
    try:
        del cfg.model.spec_augment
    except:
        pass

    model, trainer = reload_model_with_trainer(cfg)

    del model.cfg.batch_size

    model.cfg.train_ds.batch_size = batch_size
    model.cfg.validation_ds.batch_size = batch_size
    model.cfg.train_ds.max_duration = max_seconds

    cfg.model.train_ds.batch_size = batch_size
    cfg.model.validation_ds.batch_size = batch_size

    model.cfg.test_ds.batch_size = batch_size

    cfg.catskills.training_sample.max_epochs = 20
    trainer.max_epochs = cfg.catskills.training_sample.max_epochs
    
    print("MODEL")
    praml(model.cfg.train_ds)
    
    print("CFG")
    praml(cfg.model.train_ds)
    
    trainer.fit(model)
    cfg.catskills.training_sample.lesson = n+1
    root = f"{cfg.exp_manager.exp_dir}/{cfg.exp_manager.name}-lesson_{cfg.catskills.training_sample.lesson}"
    cfg.catskills.config_fn = f"{root}.yaml"
    cfg.catskills.model_fn = f"{root}.nemo"
    model.save_to(cfg.catskills.model_fn)
    save_config(cfg)

    evaluate_wer(model, cfg.model.validation_ds)
    evaluate_wer(model, cfg.model.train_ds)

if __name__=="__main__":
    import sys
    n = int(sys.argv[1])
    max_words = int(sys.argv[2])
    max_seconds = float(sys.argv[3])
    batch_size = int(sys.argv[4])
    print('starting from prior lesson', n)
    lesson(n, max_words, max_seconds, batch_size)
    print("next lesson", n+1)
