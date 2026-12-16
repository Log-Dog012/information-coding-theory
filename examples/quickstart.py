"""Small end-to-end examples for the computational companion."""

from ict import (
    BCHCode,
    ConvolutionalCode,
    FiniteField,
    hamming_code,
    huffman_code,
    encode_symbols,
    decode_symbols,
    ReedSolomonCode,
)


# Huffman source coding.
probabilities = {"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1}
source_code = huffman_code(probabilities)
source = ["A", "D", "B", "A", "C"]
bitstream = encode_symbols(source, source_code)
assert decode_symbols(bitstream, source_code) == source


# Hamming [7,4,3] code and syndrome correction.
hamming = hamming_code(3)
word = hamming.encode([1, 0, 1, 1])
received = word ^ (1 << 5)
assert hamming.decode(received, max_weight=1) == word


# Primitive binary BCH [15,7,5] code.
gf16 = FiniteField(2, [1, 1, 0, 0, 1])
bch = BCHCode(gf16, designed_distance=5)
bch_word = bch.encode(0b1011011)
bch_received = bch_word ^ (1 << 2) ^ (1 << 9)
bch_result = bch.decode(bch_received)
assert sum(bit << i for i, bit in enumerate(bch_result.codeword)) == bch_word


# Reed-Solomon [15,11,5] code over GF(16).
rs = ReedSolomonCode(gf16, designed_distance=5)
rs_word = rs.encode(list(range(1, 12)))
rs_received = rs_word.copy()
rs_received[1] = gf16.add(rs_received[1], 7)
rs_received[8] = gf16.add(rs_received[8], 5)
assert list(rs.decode(rs_received).codeword) == rs_word


# Rate-1/2 convolutional code with hard-decision Viterbi decoding.
conv = ConvolutionalCode([0b111, 0b101], constraint_length=3)
message = [1, 0, 1, 1, 0, 0, 1]
encoded = list(conv.encode(message, terminate=True))
encoded[5] ^= 1
assert list(conv.decode(encoded, final_state=0).input_bits[:len(message)]) == message

print("All quickstart examples passed.")
