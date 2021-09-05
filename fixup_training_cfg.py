from omegaconf import open_dict

def fixup_training_cfg(model):

    with open_dict(model.cfg):

        # Train dataset
        model.cfg.train_ds.num_workers = 4
        model.cfg.train_ds.pin_memory = True
        model.cfg.train_ds.use_start_end_token = True

        # Validation dataset
        model.cfg.validation_ds.num_workers = 4
        model.cfg.validation_ds.pin_memory = True
        model.cfg.validation_ds.use_start_end_token = True
