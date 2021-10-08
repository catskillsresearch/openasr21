#!/usr/bin/bash

export stm_dir=stms/$language/$phase
mkdir -p $stm_dir

for f in ../NIST/openasr21_$language/$phase/transcription/*.txt
do
  OpenASR_convert_reference_transcript.py -l $language -c 1 -o $stm_dir -i $f
done
