from omegaconf import OmegaConf
from wer_cost import wer_cost

def performance(Y):
    p = OmegaConf.create({
        'lesson': Y.catskills.lesson.lesson,
        'batch_size': Y.model.train_ds.batch_size,
        'max_duration': Y.catskills.training_sample.max_duration,
        'n_manifest': Y.catskills.training_sample.n_manifest,
        'max_epochs': Y.catskills.max_epochs,
        'lr': Y.model.optim.lr,
        'train_wer': Y.catskills.lesson.train_wer,
        'validation_wer': Y.catskills.lesson.validation_wer})
    p.wer_cost = wer_cost(p)
    return p
