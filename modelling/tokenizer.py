import re
from collections import defaultdict

import re
import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from transformers import GPT2Tokenizer
import json
import os


class BPETokenizer:
    def __init__(self, vocab_size=32000, special_tokens=None):
        if special_tokens is None:
            special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>"]
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens

    def train(self, texts, save_dir):
        tokenizer = Tokenizer(BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
        tokenizer.decoder = ByteLevelDecoder()

        trainer = BpeTrainer(
            vocab_size=self.vocab_size,
            special_tokens=self.special_tokens
        )

        tokenizer.train_from_iterator(texts, trainer=trainer)

        os.makedirs(save_dir, exist_ok=True)

        tokenizer.model.save(save_dir)
        tokenizer.save(os.path.join(save_dir, "tokenizer.json"))

    def load_gpt2_tokenizer(self, save_dir):
        return GPT2Tokenizer.from_pretrained(
            save_dir,
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>"
        )