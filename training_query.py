from omegaconf import OmegaConf

def training_query(L):
    query = f"""
select recording, start, finish, n_seconds, n_words, txt 
from corpus 
where phase='build'
and language='{L.language}' 
and txt != ''"""
    try:
        query += f'\nand n_words >= {L.min_words}'
    except:
        pass

    try:
        query += f'\nand n_seconds >= {L.min_duration}'
    except:
        pass

    try:
        query += f'\nand n_graphemes >= {L.min_graphemes}'
    except:
        pass
        
    try:
        query += f'\nand n_words <= {L.max_words}'
    except:
        pass

    try:
        query += f'\nand n_seconds <= {L.max_duration}'
    except:
        pass

    try:
        query += f'\nand n_graphemes <= {L.max_graphemes}'
    except:
        pass

    query += '\norder by recording, start, finish'
    return query

if __name__=="__main__":
    import sys
    from praml import praml
    L = OmegaConf.load(f'{sys.argv[1]}.yaml')
    praml(L.manifest)
    print(training_query(L.manifest))
