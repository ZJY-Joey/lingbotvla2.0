"""Check packed Torch MoE outputs and every input gradient against token routing."""
import torch
import torch.nn.functional as F
from lingbotvla.ops.torch_moe import torch_moe


def check_moe():
    # Preserve caller RNG, so this check cannot change the training batch noise.
    with torch.random.fork_rng():
        torch.manual_seed(17)
        for device, dtype, atol, rtol in [("cpu", torch.float64, 1e-10, 1e-10),
                                         ("cuda", torch.float32, 2e-5, 2e-5)]:
            shapes = [(5, 8), (5, 2), (4, 6, 8), (4, 6, 8), (4, 8, 6)]
            values = [torch.randn(s, device=device, dtype=dtype, requires_grad=True) for s in shapes]
            reference = [v.detach().clone().requires_grad_() for v in values]
            selected = torch.tensor([[0, 2], [1, 3], [2, 1], [3, 0], [1, 0]], device=device)
            result = torch_moe(values[0], values[1], selected, *values[2:])
            h, weights, gate, up, down = reference
            rows = []
            for t in range(5):
                routes = []
                for k in range(2):
                    e = selected[t, k]
                    inter = F.silu(F.linear(h[t], gate[e])) * F.linear(h[t], up[e])
                    routes.append(weights[t, k] * F.linear(inter, down[e]))
                rows.append(sum(routes))
            expected = torch.stack(rows)
            probe = torch.randn_like(result)
            grads = torch.autograd.grad((result * probe).sum(), values)
            expected_grads = torch.autograd.grad((expected * probe).sum(), reference)
            torch.testing.assert_close(result, expected, atol=atol, rtol=rtol)
            for got, want in zip(grads, expected_grads):
                torch.testing.assert_close(got, want, atol=atol, rtol=rtol)
            print("TORCH_MOE_REFERENCE_PASSED", device, flush=True)


if __name__ == "__main__":
    check_moe()
