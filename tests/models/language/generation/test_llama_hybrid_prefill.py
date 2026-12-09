# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E1 preserves the token-wise MLP contract across chunk boundaries."""

import pytest
import torch

from vllm.model_executor.models.llama import LlamaMLP

from ...utils import check_logprobs_close

pytestmark = pytest.mark.core_model


@pytest.mark.parametrize("num_tokens", [1, 15, 16, 17, 32, 39])
@pytest.mark.parametrize("chunk_size", [0, 16])
@torch.inference_mode()
def test_mlp_preserves_tokens_and_input(num_tokens, chunk_size, dist_init):
    torch.manual_seed(0)
    reference = LlamaMLP(64, 128, "silu").to(device="cuda", dtype=torch.bfloat16)
    chunked = LlamaMLP(64, 128, "silu", hybrid_prefill_chunk_size=chunk_size).to(
        device="cuda", dtype=torch.bfloat16
    )
    for parameter in reference.parameters():
        parameter.normal_(std=0.02)
    chunked.load_state_dict(reference.state_dict())
    x = torch.randn(num_tokens, 64, device="cuda", dtype=torch.bfloat16)
    original = x.clone()
    projected_tokens = []
    handle = chunked.gate_up_proj.register_forward_pre_hook(
        lambda module, args: projected_tokens.append(args[0].shape[0])
    )

    expected = reference(x)
    try:
        actual = chunked(x)
    finally:
        handle.remove()

    effective_size = chunk_size or num_tokens
    assert projected_tokens == [
        min(effective_size, num_tokens - start)
        for start in range(0, num_tokens, effective_size)
    ]
    torch.testing.assert_close(x, original, rtol=0, atol=0)
    assert actual.data_ptr() != x.data_ptr()
    assert actual.shape == x.shape
    assert actual.dtype == x.dtype
    assert actual.device == x.device
    if chunk_size == 0 or num_tokens <= chunk_size:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)


def test_standalone_generation_ignores_hybrid_prefill(vllm_runner, monkeypatch):
    """A positive flag must not change a worker without a producer role."""
    outputs = []
    for chunk_size in (0, 16):
        monkeypatch.setenv("VLLM_HYBRID_PREFILL_CHUNK_SIZE", str(chunk_size))
        with vllm_runner(
            "meta-llama/Llama-3.2-1B-Instruct",
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=256,
        ) as model:
            outputs.append(
                model.generate_greedy_logprobs(
                    ["Explain how rain forms. " * 16], max_tokens=8, num_logprobs=5
                )
            )
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="disabled",
        name_1="standalone",
    )
