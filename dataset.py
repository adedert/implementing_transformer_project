import re
import unicodedata

import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from torch.utils.data import DataLoader

import re
import unicodedata


# --------- WMT17 Dataset Code -----------
def clean_sentence(s: str) -> str:
    # Remove HTML tags and URLs
    s = re.sub(r'<.*?>', '', s)
    s = re.sub(r'http\S+|www\S+|https\S+', '', s, flags=re.MULTILINE)
    
    # Normalize and whitelist
    s = unicodedata.normalize("NFKC", s)
    whitelist = "abcdefghijklmnopqrstuvwxyz ÄÖÜäöüß ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,!?()[]{}:;-&$@#%£€/\|_+*¥"
    s = "".join([char for char in s if char in whitelist])
    
    # Final whitespace cleanup
    s = re.sub(r"\s+", " ", s).strip()
    return s

def clean_wmt_example(example, min_len=5, max_len=64, ratio_threshold=1.5):
    src = clean_sentence(example["translation"]["de"])
    tgt = clean_sentence(example["translation"]["en"])

    src_words = src.split()
    tgt_words = tgt.split()
    src_len, tgt_len = len(src_words), len(tgt_words)

    # Check length requirements
    if not (min_len <= src_len <= max_len) or not (min_len <= tgt_len <= max_len):
        return None

    # Check ratio (src/tgt or tgt/src)
    ratio = max(src_len, tgt_len) / max(min(src_len, tgt_len), 1)
    if ratio > ratio_threshold:
        return None

    return {"de": src, "en": tgt}


def load_wmt17_clean(split="train", lang_pair=("de", "en"), max_len=200, num_proc=1, cache_dir=None):
    """
    Download WMT17 (de-en) split, clean sentences and return a HuggingFace Dataset
    with `de` and `en` string columns (empty examples are filtered out).
    """
    #config = f"{lang_pair[0]}-{lang_pair[1]}"
    ds = load_dataset("wmt17", "de-en", split=split, cache_dir=cache_dir)

    def _map_fn(example):
        cleaned = clean_wmt_example(example, max_len=max_len)
        if cleaned is None:
            # return empty strings; we'll filter them out in the next step
            return {"de": "", "en": ""}
        return cleaned

    # Map to new cleaned columns and drop original translation column
    ds = ds.map(_map_fn, remove_columns=["translation"], num_proc=num_proc)
    # Filter out examples where cleaning produced empty strings
    ds = ds.filter(lambda ex: ex["de"] != "" and ex["en"] != "")
    return ds


class WMTDataset(Dataset):
    def __init__(self, dataset, tokenizer, max_length=128):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        src = self.dataset[idx]["de"]
        tgt = self.dataset[idx]["en"]

        src_enc = self.tokenizer(
            src,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        tgt_enc = self.tokenizer(
            tgt,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            "src": src_enc["input_ids"].squeeze(0),
            "src_mask": src_enc["attention_mask"].squeeze(0),
            "tgt": tgt_enc["input_ids"].squeeze(0),
            "tgt_mask": tgt_enc["attention_mask"].squeeze(0),
        }


def make_wmt_dataloader(tokenizer,
                        split="train",
                        batch_size=32,
                        max_length=128,
                        max_len_clean=200,
                        shuffle=True,
                        num_workers=0,
                        num_proc=1,
                        cache_dir=None):
    """
    Convenience: load, clean and wrap WMT17 split into a PyTorch DataLoader.
    Example:
      ds_loader = make_wmt_dataloader(tokenizer, split="train[:1%]", batch_size=16)
    """
    ds = load_wmt17_clean(split=split, max_len=max_len_clean, num_proc=num_proc, cache_dir=cache_dir)
    wmt_ds = WMTDataset(ds, tokenizer, max_length=max_length)
    return DataLoader(wmt_ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)




# --------- WikiText2 Dataset Code -----------
class WikiText2PrefixSuffixDataset(Dataset):
    def __init__(self, split, tokenizer, block_size, src_frac=0.75):

        assert 0.05 < src_frac < 0.95
        self.block_size = int(block_size)
        self.src_len = int(self.block_size * src_frac)
        self.tgt_len = self.block_size - self.src_len

        ds = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1", # train: 36718, validation: 3760, test: 4358
            split=split,
        )

        text = "\n\n".join(t for t in ds["text"] if len(t.strip()) > 0)

        token_ids = tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=False,
        )["input_ids"]

        token_ids = torch.tensor(token_ids, dtype=torch.long)

        # We need tgt_len+1 tokens for shifting (decoder_in vs labels),
        # so total needed per example = src_len + (tgt_len + 1) = block_size + 1
        block_len = block_size + 1
        num_tokens = (token_ids.size(0) // block_len) * block_len
        token_ids = token_ids[:num_tokens]

        self.blocks = token_ids.view(-1, block_len)

    def __len__(self):
        return self.blocks.size(0)

    def __getitem__(self, idx):
        block = self.blocks[idx]

        src = block[:self.src_len]                       # prefix (src_len, )
        tgt = block[self.src_len : self.src_len + self.tgt_len + 1]  # suffix +1 (tgt_len + 1, )

        return {
            "src": src,   # encoder input
            "tgt": tgt,   # decoder tokens (+1)
        }
    

def wt2_collate_fn(batch):
    src = torch.stack([b["src"] for b in batch], dim=0)
    tgt = torch.stack([b["tgt"] for b in batch], dim=0)
    return {
        "src": src,
        "tgt": tgt,
    }


def make_wt2_dataloader(
    tokenizer,
    split="train",
    batch_size=64,
    block_size=64,
    shuffle=True,
    src_frac=0.75,
):

    dataset = WikiText2PrefixSuffixDataset(
        split=split,
        tokenizer=tokenizer,
        block_size=block_size,
        src_frac=src_frac,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and split == "train"),
        collate_fn=wt2_collate_fn,
    )


# --------- Mutli30k Translation Dataset Code -----------
class TranslationDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=64):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        src_text = item['de']
        tgt_text = item['en']

        # 1. Tokenize ONLY the text (no special tokens yet)
        src_encoding = self.tokenizer(src_text, truncation=True, add_special_tokens=False, max_length=self.max_length - 2, return_tensors="pt")
        tgt_encoding = self.tokenizer(tgt_text, truncation=True, add_special_tokens=False, max_length=self.max_length - 2, return_tensors="pt")

        # 2. Get IDs
        src_ids = src_encoding['input_ids'].squeeze(0)
        tgt_ids = tgt_encoding['input_ids'].squeeze(0)
        
        # 3. Manually add [BOS] and [EOS]
        # Assuming you can access tokenizer.bos_token_id. If not, hardcode or fetch from config.
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        
        src_tensor = torch.cat([torch.tensor([bos_id]), src_ids, torch.tensor([eos_id])])
        tgt_tensor = torch.cat([torch.tensor([bos_id]), tgt_ids, torch.tensor([eos_id])])
        
        # 4. Pad manually 
        pad_id = self.tokenizer.pad_token_id
        
        def pad_tensor(t, length, value):
            if len(t) < length:
                return torch.cat([t, torch.full((length - len(t),), value, dtype=torch.long)])
            return t[:length]

        return {
            'src': pad_tensor(src_tensor, self.max_length, pad_id),
            'tgt': pad_tensor(tgt_tensor, self.max_length, pad_id)
        }
    

def clean_translation_example(example, min_len=5, max_len=64, ratio_threshold=1.5):
    src = clean_sentence(example["de"])
    tgt = clean_sentence(example["en"])

    src_words = src.split()
    tgt_words = tgt.split()
    src_len, tgt_len = len(src_words), len(tgt_words)

    # Check length requirements
    if not (min_len <= src_len <= max_len) or not (min_len <= tgt_len <= max_len):
        return None

    # Check ratio (src/tgt or tgt/src)
    ratio = max(src_len, tgt_len) / max(min(src_len, tgt_len), 1)
    if ratio > ratio_threshold:
        return None

    return {"de": src, "en": tgt}

def load_translation_clean(split="train", lang_pair=("de", "en"), max_len=200, num_proc=1, cache_dir=None):
    """
    Download multi30k (de-en) split, clean sentences and return a HuggingFace Dataset
    with `de` and `en` string columns (empty examples are filtered out).
    """
    #config = f"{lang_pair[0]}-{lang_pair[1]}"
    ds = load_dataset("bentrevett/multi30k", split=split, cache_dir=cache_dir)

    def _map_fn(example):
        cleaned = clean_translation_example(example, max_len=max_len)
        if cleaned is None:
            # return empty strings; we'll filter them out in the next step
            return {"de": "", "en": ""}
        return cleaned

    # Map to new cleaned columns and drop original translation column
    ds = ds.map(_map_fn, num_proc=num_proc)
    # Filter out examples where cleaning produced empty strings
    ds = ds.filter(lambda ex: ex["de"] != "" and ex["en"] != "")
    return ds


def make_translation_dataloader(tokenizer,
                        split="train",
                        batch_size=32,
                        max_length=128,
                        max_len_clean=200,
                        shuffle=True,
                        num_workers=0,
                        num_proc=1,
                        cache_dir=None):
    """
    Convenience: load, clean and wrap WMT17 split into a PyTorch DataLoader.
    Example:
      ds_loader = make_translation_dataloader(tokenizer, split="train[:1%]", batch_size=16)
    """
    ds = load_translation_clean(split=split, max_len=max_len_clean, num_proc=num_proc, cache_dir=cache_dir)
    trans_ds = TranslationDataset(ds, tokenizer, max_length=max_length)
    return DataLoader(trans_ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
