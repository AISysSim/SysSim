"""With PP > 1, each stage's DP gradient sync and Adam step cover only that stage's parameters."""

from syssim.operator_graph import OperatorGraph, OperatorNode, OperatorType
from syssim.training.memory import (
    _attn_param_count,
    _ffn_param_count,
    _norm_param_count,
    param_bytes_per_rank,
)
from syssim.training.runner import _simulate_on_hardware
from syssim.training.spec import HardwareConfig, ModelConfig, ParallelismConfig, TrainingConfig
from syssim.training.trace import Trace

MODEL = ModelConfig(
    num_layers=8, hidden_size=1024, num_attention_heads=16, num_query_groups=8,
    ffn_hidden_size=4096, seq_length=512, max_position_embeddings=512,
    vocab_size=32_000, tie_word_embeddings=False,
)
HW = HardwareConfig(
    peak_tflops_mm=1979.0, peak_tflops_math=989.0,
    peak_memory_bandwidth_GBps=3350.0, gpus_per_node=4,
    topology={"dims": ["switch"], "size": [4], "bandwidth": [200.0], "latency": [1000.0]},
)


def _stage_bytes():
    """bf16 bytes each stage owns: 4 layers each, embedding on stage 0, final norm + lm_head on 1."""
    layer = _attn_param_count(MODEL) + _ffn_param_count(MODEL) + _norm_param_count(MODEL)
    embed = MODEL.vocab_size * MODEL.hidden_size
    first = 4 * layer + embed
    last = 4 * layer + MODEL.hidden_size + embed
    return [2 * first, 2 * last]


def _two_stage_trace(distributed_optimizer):
    """One backward op per stage, on each stage's compute stream (pp_rank * 1000)."""
    g = OperatorGraph(name="pp2")
    for pp_rank in range(2):
        g.add_operator(OperatorNode(
            name=f"r{pp_rank}__bwd", op_type=OperatorType.GEMM, estimated_time_ms=1.0,
            stream_id=pp_rank * 1000, config={"pp_rank": pp_rank, "phase": "backward"},
        ))
    return Trace(
        graph=g, model=MODEL,
        parallelism=ParallelismConfig(tp=1, dp=2, pp=2),
        training=TrainingConfig(micro_batch=1, global_batch=4, dtype="bf16",
                                use_distributed_optimizer=distributed_optimizer),
        gpus_per_node=4,
    )


def _injected(trace):
    """Run the injection on a copy of the graph and return the ops it added, by kind."""
    captured = {}
    import syssim.training.runtime as runtime

    real = runtime.simulate_runtime

    def spy(graph):
        # The first call times the full graph; the report re-runs it without collectives.
        captured.setdefault("graph", graph)
        return real(graph)

    runtime.simulate_runtime = spy
    try:
        _simulate_on_hardware(trace, HW)
    finally:
        runtime.simulate_runtime = real
    ops = captured["graph"].operators.values()
    allreduce = [op for op in ops if op.name.startswith("dp_allreduce_")]
    optimizer = [op for op in ops if op.name.startswith("optimizer_step_")]
    return allreduce, optimizer


def test_stage_param_bytes_add_up_to_the_whole_model():
    from syssim.training.memory import per_pp_stage_param_bytes, sharded_param_bytes_per_rank

    par = ParallelismConfig(tp=1, dp=2, pp=2)
    tr = TrainingConfig(micro_batch=1, global_batch=4, dtype="bf16")
    stages = per_pp_stage_param_bytes(MODEL, par, tr)
    assert [pb for pb, _ in stages] == _stage_bytes()
    assert sum(pb for pb, _ in stages) == param_bytes_per_rank(MODEL, par, tr)
    assert sum(spb for _, spb in stages) == sharded_param_bytes_per_rank(MODEL, par, tr)


def test_pp2_dp_allreduce_carries_only_the_stage_gradients():
    trace = _two_stage_trace(distributed_optimizer=False)
    allreduce, _ = _injected(trace)
    par, tr = trace.parallelism, trace.training
    expected = sorted(_stage_bytes())
    assert sorted(op.config["bytes"] for op in allreduce) == expected
    whole_model = param_bytes_per_rank(MODEL, par, tr)
    assert all(op.config["bytes"] < whole_model for op in allreduce)


def test_pp2_optimizer_step_moves_only_the_stage_state():
    for dist_opt in (False, True):
        trace = _two_stage_trace(distributed_optimizer=dist_opt)
        _, optimizer = _injected(trace)
        par, tr = trace.parallelism, trace.training
        expected = []
        for pb in _stage_bytes():
            moved = 12 * pb + pb + pb
            expected.append(moved // par.data_parallel_size if dist_opt else moved)
        assert sorted(op.config["bytes_moved"] for op in optimizer) == sorted(expected)
        # Together the stages move what one unpipelined rank would.
        whole = param_bytes_per_rank(MODEL, par, tr)
        total = 14 * whole // (par.data_parallel_size if dist_opt else 1)
        assert abs(sum(op.config["bytes_moved"] for op in optimizer) - total) <= 2
