import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pe = np.zeros((seq_len, d_model), dtype=float)

    # positions in range of 0,1,2... seq_len
    posns = np.linspace(0, seq_len, seq_len, endpoint=False).reshape(seq_len, 1)
    # 2i value wrt index
    two_i = np.arange(0, d_model, 2, dtype=float)
    # freq base^(2i/d_model)
    freqs = base ** (two_i / d_model) 
    
    angles = posns/freqs

    
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles[:, :d_model // 2])
    
    return pe


    # for pos in range(seq_len):
    #     for i in range((d_model + 1) // 2):
    #         pe[pos, 2*i] = np.sin(pos/(base**(2*i/d_model)))
    #         if (2*i)+1 < d_model:
    #             pe[pos, (2*i)+1] = np.cos(pos/(base**(2*i/d_model)))

