import logging
from analyse_ctc_failures_in_model import analyse_ctc_failures_in_model

def ctc_failure_report(model):
    results = analyse_ctc_failures_in_model(model)
    num_ctc_failures, am_seq_lengths, target_seq_lengths = results
    if num_ctc_failures > 0:
        pct = num_ctc_failures * 100./ float(len(am_seq_lengths))
        conclusion = """CTC loss will fail for {num_ctc_failures} samples ({pct} % of samples)!
Increase the vocabulary size of the tokenizer so that this number becomes close to zero !"""

    else:
        conclusion = "No CTC failure cases !"

    avg_T = sum(am_seq_lengths) / float(len(am_seq_lengths))
    avg_U = sum(target_seq_lengths) / float(len(target_seq_lengths))

    avg_length_ratio = 0
    for am_len, tgt_len in zip(am_seq_lengths, target_seq_lengths):
      avg_length_ratio += (am_len / float(tgt_len))
    avg_length_ratio = avg_length_ratio / len(am_seq_lengths)

    print('CTC FAILURE REPORT\n')
    print(conclusion)
    print()
    print(f"Average Acoustic model sequence length = {avg_T}")
    print(f"Average Target sequence length = {avg_U}")
    print()
    print(f"Ratio of Average AM sequence length to target sequence length = {avg_length_ratio}")
