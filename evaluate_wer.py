def evaluate_wer (model, manifest):
    
    if 0:
        model._wer.log_prediction = True

    # Setup the test data loader and make sure the model is on GPU
    model.setup_test_data(test_data_config=manifest)
    model.cuda()

    # We will be computing Word Error Rate (WER) metric between our hypothesis and predictions.
    # WER is computed as numerator/denominator.
    # We'll gather all the test batches' numerators and denominators.
    wer_nums = []
    wer_denoms = []

    # Loop over all test batches.
    # Iterating over the model's `test_dataloader` will give us:
    # (audio_signal, audio_signal_length, transcript_tokens, transcript_length)
    # See the AudioToCharDataset for more details.
    for test_batch in model.test_dataloader():
            test_batch = [x.cuda() for x in test_batch]
            targets = test_batch[2]
            targets_lengths = test_batch[3]        
            log_probs, encoded_len, greedy_predictions = model(
                input_signal=test_batch[0], input_signal_length=test_batch[1]
            )
            # Notice the model has a helper object to compute WER
            model._wer.update(greedy_predictions, targets, targets_lengths)
            _, wer_num, wer_denom = model._wer.compute()
            model._wer.reset()
            wer_nums.append(wer_num.detach().cpu().numpy())
            wer_denoms.append(wer_denom.detach().cpu().numpy())

            # Release tensors from GPU memory
            del test_batch, log_probs, targets, targets_lengths, encoded_len, greedy_predictions

    WER = sum(wer_nums)/sum(wer_denoms)
    # We need to sum all numerators and denominators first. Then divide.
    print(f"WER = {WER}")
    return WER
