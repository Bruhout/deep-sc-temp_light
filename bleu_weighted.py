#!/usr/bin/env python3
"""
Compute both the standard (clipped) BLEU-1 score and a corpus-frequency
weighted BLEU-1 score between one or more candidate sentences and their
corresponding reference sentence(s).

Standard BLEU-1 follows the original formulation in:
    Papineni, K., Roukos, S., Ward, T., & Zhu, W. J. (2002).
    "BLEU: a Method for Automatic Evaluation of Machine Translation."
    Proceedings of ACL 2002.
using modified (clipped) unigram precision: for each unique unigram in
the candidate, its count is clipped to the max number of times that
unigram occurs in any single reference.

The weighted variant replaces clipped precision with a frequency
weighted precision, using each word's corpus-wide appearance count as
recorded in a vocab.json file (produced by the text_preprocess.py
script's build_vocab function, which stores a "token_to_count" map
alongside "token_to_idx").

Weighted precision definition:

    numerator = 0
    for every word in candidate:
        if word is in references:
            numerator += 1 / f(word)

    denominator = 0
    for every word in candidate:
        denominator += 1 / f(word)

    p1 = numerator / denominator

where f(word) is the number of times `word` appears in the entire
corpus (looked up via vocab.json's token_to_count). Rare words
(low f) contribute a larger weight than common words (high f) --- this
is the frequency-weighting analogue of TF-IDF-style down-weighting of
frequent tokens, applied to n-gram precision instead of clipped counts.

The brevity penalty (BP) is unchanged between the two variants and is
shared for a given candidate/reference pair; the final scores are
BLEU-1_standard = BP * p1_standard and BLEU-1_weighted = BP * p1_weighted.

Multiple candidate/reference pairs can be evaluated in a single run by
listing them in CANDIDATE_REFERENCE_PAIRS in main() below --- both the
standard and weighted BLEU-1 scores are computed and printed for each
pair.
"""
import json
import math
from collections import Counter


def tokenize(sentence: str):
    """Simple whitespace tokenizer with lowercasing.

    BLEU is defined over tokens; how you tokenize affects the score, but
    the algorithm itself is tokenizer-agnostic. Lowercasing here is a
    common convention but not part of the strict BLEU definition ---
    swap in a different tokenizer if you need case-sensitive scoring or
    proper punctuation handling.
    """
    return sentence.lower().strip().split()


def load_token_counts(vocab_path: str):
    """Load the token -> corpus appearance count map from vocab.json.

    Expects the vocab.json format produced by text_preprocess.py, i.e.
    a JSON object containing a "token_to_count" key. Returns an empty
    dict if the file/key is missing, in which case all words will fall
    back to the default OOV count in weighted_unigram_precision.
    """
    try:
        with open(vocab_path, 'r') as f:
            vocab = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f"Vocab file not found at given path: {vocab_path}")
        return {}
    return vocab.get('token_to_count', {})


def standard_unigram_precision(candidate_tokens, reference_tokens_list):
    """Compute the standard clipped (modified) unigram precision, p1.

    p1 = (sum over unique unigrams w in candidate of
             min(count_candidate(w), max over references of count_ref(w)))
         / (total number of unigram tokens in candidate)
    """
    candidate_counts = Counter(candidate_tokens)

    if sum(candidate_counts.values()) == 0:
        return 0.0

    # For each reference, count unigrams; then take the max count per word
    # across all references (this is the "clip against the best reference").
    max_ref_counts = Counter()
    for ref_tokens in reference_tokens_list:
        ref_counts = Counter(ref_tokens)
        for word, count in ref_counts.items():
            if count > max_ref_counts[word]:
                max_ref_counts[word] = count

    clipped_count = 0
    for word, count in candidate_counts.items():
        clipped_count += min(count, max_ref_counts.get(word, 0))

    total_candidate_unigrams = sum(candidate_counts.values())
    return clipped_count / total_candidate_unigrams


def weighted_unigram_precision(candidate_tokens, reference_tokens_list, token_to_count):
    """Compute the corpus-frequency-weighted unigram precision, p1.

    numerator   = sum over words in candidate, where word also appears
                  in (any of) the references, of 1 / f(word)
    denominator = sum over ALL words in candidate of 1 / f(word)

    f(word) is pulled from token_to_count (corpus-wide appearance
    count). Words not found in the vocab (out-of-vocabulary) default to
    a count of 1, so they get the maximum possible weight of 1.0 rather
    than causing a division by zero.
    """
    # Union of all reference words (membership test, not clipped counts).
    reference_word_set = set()
    for ref_tokens in reference_tokens_list:
        reference_word_set.update(ref_tokens)

    numerator = 0.0
    denominator = 0.0

    for word in candidate_tokens:
        f = token_to_count.get(word, 1)
        if f <= 0:
            f = 1  # guard against div-by-zero for any stray zero-count entries
        weight = 1.0 / f

        denominator += weight
        if word in reference_word_set:
            numerator += weight

    if denominator == 0.0:
        return 0.0

    return numerator / denominator


def brevity_penalty(candidate_len, reference_lens):
    """Compute the brevity penalty (BP).

    r = length of the reference whose length is closest to the candidate
        length c. If two reference lengths are equally close, the
        shorter one is chosen (per the original paper's tie-breaking rule).

    BP = 1                  if c > r
       = exp(1 - r / c)     if c <= r
    (if c == 0, BP is defined as 0 to avoid division by zero)
    """
    if candidate_len == 0:
        return 0.0

    closest_ref_len = min(
        reference_lens,
        key=lambda ref_len: (abs(ref_len - candidate_len), ref_len)
    )

    if candidate_len > closest_ref_len:
        return 1.0
    return math.exp(1 - closest_ref_len / candidate_len)


def bleu1_score(candidate: str, references, token_to_count):
    """Compute both the standard and frequency-weighted BLEU-1 score for
    a candidate against one or more reference sentences.

    references: a single string or a list of reference strings.
    token_to_count: dict mapping word -> corpus-wide appearance count,
        as loaded from vocab.json (used only for the weighted variant).
    Returns a dict with both precisions, the shared brevity penalty, and
    both final BLEU-1 scores.
    """
    if isinstance(references, str):
        references = [references]

    candidate_tokens = tokenize(candidate)
    reference_tokens_list = [tokenize(ref) for ref in references]
    reference_lens = [len(toks) for toks in reference_tokens_list]

    p1_standard = standard_unigram_precision(candidate_tokens, reference_tokens_list)
    p1_weighted = weighted_unigram_precision(candidate_tokens, reference_tokens_list, token_to_count)

    bp = brevity_penalty(len(candidate_tokens), reference_lens)

    # BLEU-1 = BP * p1 (with only unigrams, the weighted geometric mean
    # over precisions degenerates to p1 itself).
    score_standard = 0.0 if p1_standard == 0.0 else bp * p1_standard
    score_weighted = 0.0 if p1_weighted == 0.0 else bp * p1_weighted

    return {
        "candidate_length": len(candidate_tokens),
        "reference_lengths": reference_lens,
        "standard_unigram_precision": p1_standard,
        "weighted_unigram_precision": p1_weighted,
        "brevity_penalty": bp,
        "bleu1_standard": score_standard,
        "bleu1_weighted": score_weighted,
    }


def print_result(candidate, references, result):
    print(f"Candidate:                    {candidate!r}")
    print(f"References:                   {references}")
    # print(f"Candidate length (c):         {result['candidate_length']}")
    # print(f"Reference lengths:            {result['reference_lengths']}")
    # print(f"Standard precision (p1):      {result['standard_unigram_precision']:.4f}")
    # print(f"Weighted precision (p1):      {result['weighted_unigram_precision']:.4f}")
    print(f"Brevity penalty (BP):         {result['brevity_penalty']:.4f}")
    print(f"BLEU-1 score (standard):      {result['bleu1_standard']:.4f}")
    print(f"BLEU-1 score (weighted):      {result['bleu1_weighted']:.4f}")


def main():
    # Each entry is a (candidate, references) pair. `references` may be a
    # single string or a list of strings (multiple references).
    CANDIDATE_REFERENCE_PAIRS = [
        ("now quantum phenomenon occurred now now measured",
         "the quantum entanglement occurred and was measured"),
        ("quantum droid parliament unc fruit ferrari mobile and the on of at",
         "quantum apple parliament government fruit labour mobile and the on of at"),
        ("the cat sat",
         "the cat sat on the mat"),
        ("the cat sat on the mat",
         ["a dog sat on the mat", "the cat lay on the mat"]),
    ]

    vocab = "data/txt/vocab.json"
    token_to_count = load_token_counts(vocab)

    for i, (candidate, references) in enumerate(CANDIDATE_REFERENCE_PAIRS, start=1):
        refs = references.split('||') if isinstance(references, str) and '||' in references else references
        result = bleu1_score(candidate, refs, token_to_count)

        print(f"\n=== Pair {i} ===")
        print_result(candidate, refs, result)


if __name__ == "__main__":
    main()
