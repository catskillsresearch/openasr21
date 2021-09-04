from enable_bn_se import enable_bn_se

def semifreeze_encoder.py(model):
    model.encoder.freeze()
    model.encoder.apply(enable_bn_se)
