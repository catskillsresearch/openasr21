from omegaconf import OmegaConf

def praml(cfg):
    print(OmegaConf.to_yaml(cfg))
