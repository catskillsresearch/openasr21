#!/usr/bin/bash
export challenge=openasr21
export language=farsi
export model=10186
export maxduration=12
export stage=../NIST
export samplerate=16000
declare -a methods=("gold" "split_to_12_seconds" "coalesce_to_12_seconds")
declare -a phases=("build" "dev")

for phase in "${phases[@]}" 
do
    export phase
    for method in "${methods[@]}"
    do
	export method
	experiment.sh & 
    done
done
