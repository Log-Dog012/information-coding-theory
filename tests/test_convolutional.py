from ict import ConvolutionalCode


def test_viterbi_round_trip_with_single_error():
    code = ConvolutionalCode([0b111, 0b101], constraint_length=3)
    message = [1, 0, 1, 1, 0, 0, 1]
    encoded = list(code.encode(message, terminate=True))
    encoded[5] ^= 1
    result = code.decode(encoded, final_state=0)
    assert list(result.input_bits[:len(message)]) == message
    assert result.metric == 1
