import tiktoken
from typing import List

class Tokenizer:
  class Tokenizer:
      def __init__(self, encoding):
          # TODO(human): Store the tiktoken encoding
          pass

      @classmethod
      def from_pretrained(cls, name: str):
          # TODO(human): Load encoding and return Tokenizer instance
          pass

      def encode(self, text: str) -> List[int]:
          # TODO(human): Encode single text
          pass

      def decode(self, ids: List[int]) -> str:
          # TODO(human): Decode single sequence
          pass

      @property
      def vocab_size(self) -> int:
          # TODO(human): Return vocab size
          pass