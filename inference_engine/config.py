from dataclasses import dataclass

@dataclass
class ModelConfig:
    # Architecture
    d_model: int
    n_heads: int
    n_layers: int
    max_seq_len: int

    activation: str = "gelu"
    dropout: float = 0.1
    tokenizer_name: str = "gpt2"

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0
        assert 0 <= self.dropout <= 1
        assert self.activation in ["gelu", "relu", "swiglu"]

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
    
    @property
    def d_ff(self) -> int:
        return 4 * self.d_model
    
    @classmethod
    def small(cls):
        return cls(d_model = 256,
            n_heads = 4,
            n_layers = 4,
            max_seq_len = 512)

    @classmethod
    def medium(cls):
        return cls(d_model = 768,
            n_heads = 12,
            n_layers = 12,
            max_seq_len = 1024)
    
@dataclass
class DataConfig: 
    batch_size: int
    split: str
    shuffle: bool = False
    num_samples: int | None = None
    num_workers: int = 0

    def __post_init__(self):
        assert self.split in ['train', 'valid']

    @classmethod 
    def train(cls, batch_size: int, num_samples: int | None = None):
        return cls(batch_size = batch_size, 
                   num_samples = num_samples,
                   split = "train", 
                   shuffle = True)
    @classmethod 
    def valid(cls, batch_size: int, num_samples: int | None = None):
        return cls(batch_size = batch_size, 
                   num_samples = num_samples,
                   split = "valid", 
                   shuffle = False)


# Quick test to add at bottom of file:
if __name__ == "__main__":
    small = ModelConfig.small()
    print(small)

    train_cfg = DataConfig.train(batch_size=32)
    valid_cfg = DataConfig.valid(batch_size=32, num_samples=500)
    print("\nTrain Config:", train_cfg)
    print("Valid Config:", valid_cfg)



