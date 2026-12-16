"""Rate-1/n convolutional encoders and hard-decision Viterbi decoding."""

from __future__ import annotations

from dataclasses import dataclass


def _parity(value: int) -> int:
    return value.bit_count() & 1


@dataclass(frozen=True)
class ViterbiResult:
    input_bits: tuple[int, ...]
    metric: int
    final_state: int


class ConvolutionalCode:
    """A binary rate-1/n convolutional code.

    Generator polynomials are integer bit masks. Bit j is the coefficient of
    D**j, with D**0 multiplying the current input bit. The register contains
    the current bit followed by the previous K-1 input bits.
    """

    def __init__(self, generators: tuple[int, ...] | list[int], constraint_length: int):
        self.generators = tuple(int(g) for g in generators)
        self.constraint_length = int(constraint_length)
        if not self.generators or any(g <= 0 for g in self.generators):
            raise ValueError("at least one non-zero generator polynomial is required")
        if self.constraint_length < 2:
            raise ValueError("constraint length must be at least 2")
        if any(g >= (1 << self.constraint_length) for g in self.generators):
            raise ValueError("generator polynomial exceeds the constraint length")
        self.n_outputs = len(self.generators)
        self.n_states = 1 << (self.constraint_length - 1)
        self.memory_mask = self.n_states - 1

    @property
    def rate(self) -> float:
        return 1.0 / self.n_outputs

    def transition(self, state: int, bit: int) -> tuple[int, tuple[int, ...]]:
        if not 0 <= state < self.n_states or bit not in (0, 1):
            raise ValueError("invalid state or input bit")
        register = ((state << 1) | bit) & ((1 << self.constraint_length) - 1)
        output = tuple(_parity(register & generator) for generator in self.generators)
        next_state = register & self.memory_mask
        return next_state, output

    def encode(self, bits: list[int] | tuple[int, ...], terminate: bool = True) -> tuple[int, ...]:
        data = [int(bit) for bit in bits]
        if any(bit not in (0, 1) for bit in data):
            raise ValueError("input must be binary")
        if terminate:
            data += [0] * (self.constraint_length - 1)
        state = 0
        output: list[int] = []
        for bit in data:
            state, symbols = self.transition(state, bit)
            output.extend(symbols)
        return tuple(output)

    def decode(
        self,
        received: list[int] | tuple[int, ...],
        final_state: int | None = 0,
    ) -> ViterbiResult:
        """Decode a hard-decision bit stream by the Viterbi algorithm."""
        received = tuple(int(bit) for bit in received)
        if len(received) % self.n_outputs:
            raise ValueError("received length must be a multiple of output count")
        if any(bit not in (0, 1) for bit in received):
            raise ValueError("received symbols must be binary")
        steps = len(received) // self.n_outputs
        infinity = 10**18
        metrics = [infinity] * self.n_states
        metrics[0] = 0
        predecessors: list[list[tuple[int, int] | None]] = []

        for time in range(steps):
            target = received[time * self.n_outputs:(time + 1) * self.n_outputs]
            new_metrics = [infinity] * self.n_states
            back: list[tuple[int, int] | None] = [None] * self.n_states
            for state, metric in enumerate(metrics):
                if metric == infinity:
                    continue
                for bit in (0, 1):
                    next_state, output = self.transition(state, bit)
                    branch_metric = sum(a != b for a, b in zip(output, target))
                    candidate = metric + branch_metric
                    if candidate < new_metrics[next_state]:
                        new_metrics[next_state] = candidate
                        back[next_state] = (state, bit)
            metrics = new_metrics
            predecessors.append(back)

        if final_state is None:
            state = min(range(self.n_states), key=lambda s: metrics[s])
        else:
            if not 0 <= final_state < self.n_states:
                raise ValueError("invalid final state")
            state = final_state
        if metrics[state] == infinity:
            raise ValueError("no trellis path reaches the requested final state")
        best_metric = metrics[state]
        decoded = [0] * steps
        for time in range(steps - 1, -1, -1):
            predecessor = predecessors[time][state]
            if predecessor is None:
                raise RuntimeError("broken Viterbi traceback")
            previous_state, bit = predecessor
            decoded[time] = bit
            state = previous_state
        return ViterbiResult(tuple(decoded), int(best_metric), final_state if final_state is not None else min(range(self.n_states), key=lambda s: metrics[s]))
