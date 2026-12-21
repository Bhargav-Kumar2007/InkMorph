
def greedy_decode(log_probs, input_lengths, vocabulary):
    """
    Decode CRNN output using greedy CTC decoding.

    Args:
        log_probs: T x B x C
        input_lengths: CPU tensor containing valid lengths
        vocabulary: CharacterVocabulary

    Returns:
        List of predicted text strings.
    """

    predictions = log_probs.argmax(dim=-1)
    predictions = predictions.transpose(0, 1).detach().cpu()

    results = []

    for sequence, length in zip(
        predictions,
        input_lengths.tolist()
    ):

        output = []
        previous = None

        for token in sequence[:length].tolist():

            if token != previous and token != vocabulary.blank_index:

                character = vocabulary.idx_to_char.get(token)

                if character is not None:
                    output.append(character)

            previous = token

        results.append("".join(output))

    return results


def edit_distance(reference, prediction):
    """
    Levenshtein distance using O(min(n,m)) memory.
    """

    if len(reference) < len(prediction):
        reference, prediction = prediction, reference

    previous = list(range(len(prediction) + 1))

    for i, ref_char in enumerate(reference, start=1):

        current = [i]

        for j, pred_char in enumerate(prediction, start=1):

            substitution = (
                previous[j - 1]
                + (ref_char != pred_char)
            )

            insertion = current[j - 1] + 1

            deletion = previous[j] + 1

            current.append(
                min(
                    substitution,
                    insertion,
                    deletion
                )
            )

        previous = current

    return previous[-1]


def calculate_cer(references, predictions):
    """
    Corpus-level Character Error Rate.

    CER = total edit distance / total reference characters.
    """

    if len(references) != len(predictions):
        raise ValueError("Reference/prediction count mismatch")

    total_errors = 0
    total_characters = 0

    for reference, prediction in zip(
        references,
        predictions
    ):

        total_errors += edit_distance(
            reference,
            prediction
        )

        total_characters += len(reference)

    if total_characters == 0:
        raise ValueError("Empty reference corpus")

    return total_errors / total_characters
