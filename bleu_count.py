import json
import math
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import EurDataset, collate_data
from models.transceiver import DeepSC
from utils import SNR_to_noise, greedy_decode, SeqtoText

parser = argparse.ArgumentParser()
parser.add_argument('--data-dir', default='txt/train_data.pkl', type=str)
parser.add_argument('--vocab-file', default='txt/vocab.json', type=str)
parser.add_argument('--checkpoint-path', default='checkpoints/deepsc-Rayleigh', type=str)
parser.add_argument('--channel', default='Rayleigh', type=str)
parser.add_argument('--MAX-LENGTH', default=30, type=int)
parser.add_argument('--MIN-LENGTH', default=4, type=int)
parser.add_argument('--d-model', default=128, type=int)
parser.add_argument('--dff', default=512, type=int)
parser.add_argument('--num-layers', default=4, type=int)
parser.add_argument('--num-heads', default=8, type=int)
parser.add_argument('--batch-size', default=64, type=int)
parser.add_argument('--epochs', default=2, type=int)
parser.add_argument('--bert-config-path', default='bert/cased_L-12_H-768_A-12/bert_config.json', type=str)
parser.add_argument('--bert-checkpoint-path', default='bert/cased_L-12_H-768_A-12/bert_model.ckpt', type=str)
parser.add_argument('--bert-dict-path', default='bert/cased_L-12_H-768_A-12/vocab.txt', type=str)

device = torch.device("cuda:0")


def tokenize(sentence: str):
    return sentence.lower().strip().split()


def load_vocab(vocab_path: str):
    """Load vocab.json once and return both the token->idx map and the
    token->corpus-count map (as produced by text_preprocess.py)."""
    with open(vocab_path, 'r') as f:
        vocab = json.load(f)
    return vocab.get('token_to_idx', {}), vocab.get('token_to_count', {})


def weighted_unigram_precision(candidate_tokens, reference_tokens_list, token_to_count):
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
    if isinstance(references, str):
        references = [references]

    candidate_tokens = tokenize(candidate)
    reference_tokens_list = [tokenize(ref) for ref in references]
    reference_lens = [len(toks) for toks in reference_tokens_list]

    p1 = weighted_unigram_precision(candidate_tokens, reference_tokens_list, token_to_count)
    bp = brevity_penalty(len(candidate_tokens), reference_lens)

    score = 0.0 if p1 == 0.0 else bp * p1

    return {
        "candidate_length": len(candidate_tokens),
        "reference_lengths": reference_lens,
        "weighted_unigram_precision": p1,
        "brevity_penalty": bp,
        "bleu1": score,
    }


def compute_bleu_scores_batch(candidates, references, token_to_count):
    """Compute bleu1 scores for a batch of corresponding
    (candidate, reference) sentence pairs.

    candidates and references are equal-length lists of sentence strings;
    element i of `references` is treated as the single reference for
    element i of `candidates`.

    Returns a list of float BLEU-1 scores, one per pair.
    """
    return [
        bleu1_score(candidate, reference, token_to_count)["bleu1"]
        for candidate, reference in zip(candidates, references)
    ]


def performance(args, SNR, net, token_to_idx, token_to_count, pad_idx, start_idx, end_idx):
    test_eur = EurDataset('test')
    test_iterator = DataLoader(test_eur, batch_size=args.batch_size, num_workers=0,
                               pin_memory=True, collate_fn=collate_data)

    StoT = SeqtoText(token_to_idx, end_idx)
    score = []
    net.eval()
    with torch.no_grad():
        for epoch in range(args.epochs):
            Tx_word = []
            Rx_word = []

            for snr in tqdm(SNR):
                word = []
                target_word = []
                noise_std = SNR_to_noise(snr)

                for sents in test_iterator:

                    sents = sents.to(device)
                    target = sents

                    out = greedy_decode(net, sents, noise_std, args.MAX_LENGTH, pad_idx,
                                        start_idx, args.channel)

                    sentences = out.cpu().numpy().tolist()
                    result_string = list(map(StoT.sequence_to_text, sentences))
                    word = word + result_string

                    target_sent = target.cpu().numpy().tolist()
                    result_string = list(map(StoT.sequence_to_text, target_sent))
                    target_word = target_word + result_string

                Tx_word.append(word)
                Rx_word.append(target_word)

            bleu_score = []
            for sent1, sent2 in zip(Tx_word, Rx_word):
                # 1-gram, corpus-frequency weighted BLEU
                bleu_score.append(compute_bleu_scores_batch(sent1, sent2, token_to_count))  # 7*num_sent
            bleu_score = np.array(bleu_score)
            bleu_score = np.mean(bleu_score, axis=1)
            score.append(bleu_score)

    score1 = np.mean(np.array(score), axis=0)

    return score1


if __name__ == '__main__':
    args = parser.parse_args()
    SNR = [0, 3, 6, 9, 12, 15, 18]

    args.vocab_file = 'data/' + args.vocab_file
    token_to_idx, token_to_count = load_vocab(args.vocab_file)
    num_vocab = len(token_to_idx)
    pad_idx = token_to_idx["<PAD>"]
    start_idx = token_to_idx["<START>"]
    end_idx = token_to_idx["<END>"]

    """ define optimizer and loss function """
    deepsc = DeepSC(args.num_layers, num_vocab, num_vocab,
                        num_vocab, num_vocab, args.d_model, args.num_heads,
                        args.dff, 0.1).to(device)

    checkpoint = torch.load("/content/checkpoints/deepsc-Rayleigh/checkpoint_80_europarl.pth")
    deepsc.load_state_dict(checkpoint)
    print('model load!')

    bleu_score = performance(args, SNR, deepsc, token_to_idx, token_to_count, pad_idx, start_idx, end_idx)
    print(bleu_score)
