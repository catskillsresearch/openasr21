#!/usr/bin/bash
export challenge=openasr21
export language=farsi
export model=20079
export stage=../NIST
export samplerate=16000
export phase=eval
asr_with_timecode.py $stage $samplerate $challenge $language $phase $model


