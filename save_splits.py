from save_split import save_split
from halve_split import halve_split  

def save_splits(signal, sample_rate, artifact, split):
    n = 0
    while len(split) > 1:
        n += len(split)
        for text, (start, end) in split:
            save_split(signal, sample_rate, artifact, text, start, end)
        split = halve_split(split)
    return n
