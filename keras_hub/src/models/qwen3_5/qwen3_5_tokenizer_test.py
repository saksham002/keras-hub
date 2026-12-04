from keras_hub.src.models.qwen3_5.qwen3_5_tokenizer import Qwen3_5Tokenizer
from keras_hub.src.tests.test_case import TestCase


class Qwen3_5TokenizerTest(TestCase):
    def setUp(self):
        self.merges = ["- b", ") -", "1 2", "Ã ©"]
        self.vocab = [")", "-", "b", "-b", ")-", "1", "2", "12"]
        self.vocab += ["Ã", "©", "Ã©"]
        self.vocab += ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]
        self.vocab += ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]
        self.vocab += ["<|video_pad|>"]
        self.vocab = dict([(token, i) for i, token in enumerate(self.vocab)])
        self.tokenizer = Qwen3_5Tokenizer(
            vocabulary=self.vocab, merges=self.merges, dtype="string"
        )

    def test_splits_text_like_the_reference_tokenizer(self):
        # Punctuation, letters and each digit are separate words, so no merge
        # crosses them. Unsplit, the merges would give [")", "-b", "12"].
        self.assertAllEqual(self.tokenizer(")-b12"), [")-", "b", "1", "2"])

    def test_nfc_normalization(self):
        # "e" followed by a combining acute accent becomes the single "é".
        self.assertAllEqual(self.tokenizer("é"), ["Ã©"])
