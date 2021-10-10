# Please make NeMo be quiet

import nemo
import librosa, logging
logger = logging.getLogger('nemo_logger')
logger.setLevel(logging.ERROR)
logger.disabled = True
logger.propagate = False
