"""Computational companion to introductory information and coding theory."""

from .algebraic_codes import (
    BCHCode,
    CyclicCode,
    DecodeResult,
    ReedSolomonCode,
    berlekamp_massey,
    binary_goppa_code,
    find_primitive_polynomial,
    minimal_polynomial,
    primitive_binary_bch,
    quadratic_residue_code,
)
from .convolutional import ConvolutionalCode, ViterbiResult
from .finite_field import FiniteField, is_irreducible
from .information import (
    blahut_arimoto,
    conditional_entropy_y_given_x,
    entropy,
    joint_entropy,
    mutual_information,
)
from .linear_codes import (
    LinearCode,
    QaryLinearCode,
    golay_code,
    hadamard_code,
    hadamard_matrix,
    hamming_code,
    hamming_distance,
    hamming_weight,
    qary_hamming_code,
    reed_muller_code,
)
from .lossy import ScalarQuantizer, lloyd_max, rate_distortion_blahut_arimoto
from .source_coding import (
    canonical_prefix_code,
    decode_symbols,
    encode_symbols,
    huffman_code,
    is_instantaneous,
    is_prefix_free,
    kraft_sum,
    sardinas_patterson,
    shannon_code,
    shannon_fano_code,
)

__all__ = [
    "BCHCode", "CyclicCode", "DecodeResult", "ReedSolomonCode",
    "berlekamp_massey", "binary_goppa_code", "find_primitive_polynomial", "minimal_polynomial",
    "primitive_binary_bch", "quadratic_residue_code", "ConvolutionalCode", "ViterbiResult",
    "FiniteField", "is_irreducible", "blahut_arimoto",
    "conditional_entropy_y_given_x", "entropy", "joint_entropy",
    "mutual_information", "LinearCode", "QaryLinearCode", "golay_code", "hadamard_code",
    "hadamard_matrix", "hamming_code", "hamming_distance", "hamming_weight", "reed_muller_code",
    "ScalarQuantizer", "lloyd_max", "rate_distortion_blahut_arimoto", "canonical_prefix_code",
    "decode_symbols", "encode_symbols", "huffman_code",
    "is_instantaneous", "is_prefix_free", "kraft_sum",
    "sardinas_patterson", "shannon_code", "shannon_fano_code",
]
