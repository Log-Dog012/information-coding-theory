import math
from ict import entropy, mutual_information, blahut_arimoto, lloyd_max


def test_entropy_and_mutual_information():
    assert abs(entropy([0.5, 0.5]) - 1.0) < 1e-12
    joint = [[0.5, 0.0], [0.0, 0.5]]
    assert abs(mutual_information(joint) - 1.0) < 1e-12


def test_bsc_capacity():
    channel = [[0.9, 0.1], [0.1, 0.9]]
    capacity, input_distribution, _ = blahut_arimoto(channel)
    expected = 1 + 0.9 * math.log2(0.9) + 0.1 * math.log2(0.1)
    assert abs(capacity - expected) < 1e-8
    assert abs(input_distribution[0] - 0.5) < 1e-6


def test_lloyd_max_quantizer():
    samples = [-2, -1, -0.5, 0, 0.2, 0.8, 1.2, 2]
    quantizer = lloyd_max(samples, levels=3)
    indices = quantizer.encode(samples)
    reconstructed = quantizer.decode(indices)
    assert len(reconstructed) == len(samples)
    assert quantizer.distortion >= 0


def test_binary_rate_distortion():
    from ict import rate_distortion_blahut_arimoto
    rate, channel, distortion = rate_distortion_blahut_arimoto(
        [0.5, 0.5], [[0, 1], [1, 0]], target_distortion=0.1
    )
    expected = 1 + 0.1 * math.log2(0.1) + 0.9 * math.log2(0.9)
    assert abs(rate - expected) < 1e-5
    assert abs(distortion - 0.1) < 1e-5
    assert all(abs(sum(row) - 1.0) < 1e-8 for row in channel)
