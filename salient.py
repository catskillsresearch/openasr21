def salient(cfg):
    C = cfg.catskills
    try:
        T = C.training_sample     
        ttime = C.training_end_time - C.training_start_time
        if ttime < 0:
            ttime = 600
        optimizer = cfg.model.optim.name
        return (C.language, C.lesson.lesson,
                C.lesson.batch_size, C.lesson.max_epochs,
                ttime,
                optimizer,
                C.lesson.optim.lr,
                C.lesson.validation_wer, C.lesson.train_wer, 
                T.min_duration if 'min_duration' in T else 0, 
                T.max_duration if 'max_duration' in T else 1000, 
                T.min_words if 'min_words' in T else 0, 
                T.max_words if 'max_words' in T else 1000, 
                T.min_graphemes if 'min_graphemes' in T else 0, 
                T.max_graphemes if 'max_graphemes' in T else 1000, 
                T.n_manifest,
                T.n_train,
                T.n_validation)
    except:
        return None
