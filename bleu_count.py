#!/usr/bin/env python3
"""
Compute the 1-gram (BLEU-1) score between a candidate sentence and one or
more reference sentences, following the original formulation in:

    Papineni, K., Roukos, S., Ward, T., & Zhu, W. J. (2002).
    "BLEU: a Method for Automatic Evaluation of Machine Translation."
    Proceedings of ACL 2002.

Key technical details implemented correctly:
  1. Modified (clipped) n-gram precision: for each unique unigram in the
     candidate, its count is clipped to the MAXIMUM number of times that
     unigram occurs in ANY single reference (not summed across references).
  2. Brevity penalty (BP): penalizes candidates shorter than the
     "effective" reference length. BP = 1 if c > r, else exp(1 - r/c),
     where r is the length of the reference closest to the candidate
     length (ties broken by choosing the shorter reference).
  3. BLEU-1 = BP * p1, since with only one n-gram order the weighted
     geometric mean over precisions degenerates to p1 itself
     (BLEU = BP * exp(sum(w_n * log p_n)), with w_1 = 1 for unigrams only).
  4. Handles the case where the candidate has zero unigrams or zero
     clipped matches (score = 0), avoiding log(0) issues.

Usage:
    python bleu1.py "the cat sat on the mat" "the cat is on the mat"

    Multiple references can be supplied by separating them with '||':
    python bleu1.py "the cat sat on the mat" "the cat is on the mat||a cat sat on the mat"
"""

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


def modified_unigram_precision(candidate_tokens, reference_tokens_list):
    """Compute clipped (modified) unigram precision, p1.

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


def bleu1_score(candidate: str, references):
    """Compute the full BLEU-1 score for a candidate against one or more
    reference sentences.

    references: a single string or a list of reference strings.
    Returns a dict with the precision, brevity penalty, and final score.
    """
    if isinstance(references, str):
        references = [references]

    candidate_tokens = tokenize(candidate)
    reference_tokens_list = [tokenize(ref) for ref in references]
    reference_lens = [len(toks) for toks in reference_tokens_list]

    p1 = modified_unigram_precision(candidate_tokens, reference_tokens_list)
    bp = brevity_penalty(len(candidate_tokens), reference_lens)

    # BLEU-1 = BP * exp(w1 * log(p1)), with w1 = 1 for unigram-only BLEU.
    # If p1 is 0, the score is 0 (log(0) is undefined, so we short-circuit).
    score = 0.0 if p1 == 0.0 else bp * math.exp(1.0 * math.log(p1))

    return {
        "candidate_length": len(candidate_tokens),
        "reference_lengths": reference_lens,
        "modified_unigram_precision": p1,
        "brevity_penalty": bp,
        "bleu1": score,
    }


def main():
    references = "The cat sat on the mat"
    candidate = "The cat sat on the"

    result = bleu1_score(candidate, references)

    print(f"Candidate:              {candidate!r}")
    print(f"References:             {references}")
    print(f"Candidate length (c):   {result['candidate_length']}")
    print(f"Reference lengths:      {result['reference_lengths']}")
    print(f"Modified precision (p1):{result['modified_unigram_precision']:.4f}")
    print(f"Brevity penalty (BP):   {result['brevity_penalty']:.4f}")
    print(f"BLEU-1 score:           {result['bleu1']:.4f}")


if __name__ == "__main__":
    main()