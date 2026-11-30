"""
FlatQuant: Flatness-aware Post-Training Quantization for LLMs
==============================================================

Implementation based on the official FlatQuant repository:
  https://github.com/ruikangliu/FlatQuant

Algorithm overview
------------------
FlatQuant learns per-layer affine transformations that make weight and
activation distributions "flatter" (more uniform), reducing quantization
error.  Each transformation is a Kronecker-decomposed orthogonal matrix
with optional diagonal scaling and learnable clipping.

Pipeline (in order):
  1. apply_flatquant_to_model   — wrap attention / MLP with FlatQuant modules
  2. calibrate_flat_quant       — layer-by-layer MSE training of transforms
  3. reparameterize_model       — fold transforms into weights / LayerNorm
  4. strip_flatquant_wrappers   — restore plain nn.Linear for downstream use

During calibration each layer is trained independently:
  • FP reference output is computed with the original (unwrapped) weights
  • Quantized output is computed with transforms + fake quantisation
  • MSE loss between the two is minimised to learn optimal transforms

File layout
-----------
  Part 1 — Fake Quantizers           (weight & activation)
  Part 2 — Kronecker Transform       (learnable orthogonal via SVD)
  Part 3 — FlatQuantLinear           (linear + transform + quantisation)
  Part 4 — LLaMA Module Wrappers     (Attention, MLP)
  Part 5 — Model-Level Operations    (apply, calibrate, reparameterize, strip)
  Part 6 — Save / Load Transforms
"""

import functools
import gc
import logging
import math
import os
import time
from collections.abc import Callable
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ADC.llama.core.grad_functions import floor_ste, round_ste

logger = logging.getLogger(__name__)


# =========================================================================
# Part 1 — Fake Quantizers (used during FlatQuant calibration only)
# =========================================================================

class _WeightQuantizer(nn.Module):
    """Symmetric per-channel fake quantizer for weights.

    Quantizes and immediately dequantizes (fake-quant) to simulate
    quantization error during training while keeping gradients flowing.
    """

    def __init__(self, bits: int = 8):
        super().__init__()
        self.bits = bits
        self.maxq = 2 ** (bits - 1) - 1
        self.scale: torch.Tensor | None = None

    def find_params(self, weight: torch.Tensor) -> None:
        w_max = weight.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        self.scale = w_max / self.maxq

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        if self.scale is None:
            self.find_params(weight)
        return (
            (weight / self.scale).round().clamp(-self.maxq - 1, self.maxq) * self.scale
        )


class _ActivationQuantizer(nn.Module):
    """Symmetric per-token fake quantizer for activations.

    Optionally supports Learnable Activation Clipping (LAC), where a
    sigmoid-gated clip factor is trained to find optimal clipping bounds.
    """

    def __init__(self, bits: int = 8, lac: bool = False):
        super().__init__()
        self.bits = bits
        self.maxq = 2 ** (bits - 1) - 1
        self.lac = lac
        if lac:
            self.clip_factor = nn.Parameter(torch.tensor(4.0))
            self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Cast to float32: in float16 the clamp(min=1e-8) is a no-op
        # (1e-8 < float16 min subnormal ~6e-8 → rounds to 0), making
        # scale=0 possible → 0/0=NaN in backward even though forward
        # looks fine (round(inf).clamp()*0 = 0).
        orig_dtype = x.dtype
        x = x.float()
        x_max = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        if self.lac:
            x_max = x_max * self.sigmoid(self.clip_factor)
        scale = x_max / self.maxq
        return ((x / scale).round().clamp(-self.maxq - 1, self.maxq) * scale).to(orig_dtype)


# =========================================================================
# Part 2 — Kronecker-decomposed SVD Transform
# =========================================================================
#
# Core FlatQuant transformation.
#
#   Forward:  T(x) = (x * diag_scale) @ kron(L, R)
#   Inverse:  T⁻¹(w) = (w / diag_scale) @ kron(L⁻¹, R⁻¹)
#
# L, R are factored via SVD:  L = U_L @ diag(s_L) @ V_L^T
# U, V are constrained orthogonal through the Cayley parametrization.
#
# Key property: without quantization the transforms cancel:
#   T(x) @ T⁻¹(W)^T  =  x @ W^T
# With quantization the error is reduced because both x and W have
# "flatter" distributions after transformation.
# =========================================================================


def _kronecker_matmul(
    x: torch.Tensor, mat_l: torch.Tensor, mat_r: torch.Tensor,
) -> torch.Tensor:
    """Efficient Kronecker product matmul:  x @ kron(mat_l, mat_r).

    Avoids forming the full Kronecker product by exploiting its structure:
    reshape x to 3-D, apply mat_r (right), then mat_l (left).
    """
    shape = x.shape
    x = x.reshape(-1, mat_l.shape[0], mat_r.shape[0])
    x = torch.matmul(x, mat_r)
    x = torch.matmul(mat_l.T, x)
    return x.reshape(shape)


def _get_decompose_dim(n: int) -> tuple[int, int]:
    """Factor *n* into (p, q) with p*q == n and p ≈ q.

    Uses the identity  n = (a − b)(a + b)  where  a² − b² = n.
    """
    a = int(math.sqrt(n))
    if a * a < n:
        a += 1
    while True:
        tmp = a * a - n
        b = int(math.sqrt(tmp))
        if b * b == tmp:
            break
        a += 1
    return a - b, a + b


def _random_orthogonal(size: int) -> torch.Tensor:
    """Random orthogonal matrix via QR decomposition (Haar measure).

    Computed in float64 for numerical precision (matching upstream which
    uses numpy/scipy), then converted to float32.
    """
    h = torch.randn(size, size, dtype=torch.float64)
    q, r = torch.linalg.qr(h)
    q = q @ torch.diag(torch.sign(torch.diag(r)))
    return q.float()


def _hadamard_matrix(n: int) -> torch.Tensor:
    """Return the normalized n×n Hadamard matrix (float32).

    Uses recursive Sylvester construction:
        H_1 = [[1]],  H_{2k} = (1/√2) [[H_k, H_k], [H_k, -H_k]]

    The returned matrix satisfies H @ H.T = I (orthogonal).
    n must be a power of two.
    """
    assert n >= 1 and (n & (n - 1)) == 0, f"Hadamard requires power-of-2 size, got {n}"
    h = torch.ones(1, 1, dtype=torch.float64)
    cur = 1
    while cur < n:
        h = torch.cat([torch.cat([h, h], dim=1),
                       torch.cat([h, -h], dim=1)], dim=0)
        cur *= 2
    return (h / math.sqrt(n)).float()


def _init_kronecker_hadamard(trans: "KroneckerTransform") -> None:
    """Re-initialize Kronecker factors so P ≈ H_left ⊗ H_right.

    Sets  u_left = H_left,  v_left = I  →  mat_l = H_left @ I @ I.T = H_left
    and equivalently for the right factor, so the full transform starts as a
    pure (normalized) Hadamard rotation.  diag_left / diag_right are reset
    to ones (no anisotropic scaling at initialization).

    Only applied when both left_size and right_size are powers of two;
    silently falls back to the current weights otherwise.
    """
    def _is_pow2(n: int) -> bool:
        return n >= 1 and (n & (n - 1)) == 0

    if not (_is_pow2(trans.left_size) and _is_pow2(trans.right_size)):
        logger.debug(
            "_init_kronecker_hadamard: skipping (left=%d right=%d not both pow2)",
            trans.left_size, trans.right_size,
        )
        return

    dev = trans.diag_left.device

    def _reinit(m: nn.Linear, w: torch.Tensor) -> None:
        """Replace the parametrized weight's base point with *w*."""
        torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
        m.weight.data = w.to(dev)
        nn.utils.parametrizations.orthogonal(
            m, orthogonal_map="matrix_exp", use_trivialization=True,
        )

    h_l   = _hadamard_matrix(trans.left_size)
    h_r   = _hadamard_matrix(trans.right_size)
    eye_l = torch.eye(trans.left_size)
    eye_r = torch.eye(trans.right_size)

    _reinit(trans.u_left,  h_l)
    _reinit(trans.v_left,  eye_l)
    _reinit(trans.u_right, h_r)
    _reinit(trans.v_right, eye_r)

    trans.diag_left.data.fill_(1.0)
    trans.diag_right.data.fill_(1.0)


class KroneckerTransform(nn.Module):
    """Learnable Kronecker-decomposed transform with optional diagonal.

    Parameters
    ----------
    dim : int
        Input dimension (automatically factored into left × right).
    add_diag : bool
        Whether to include a learnable per-channel diagonal scale.
    """

    def __init__(self, dim: int, add_diag: bool = False):
        super().__init__()
        left_size, right_size = _get_decompose_dim(dim)
        self.left_size = left_size
        self.right_size = right_size
        self.dim = dim

        # Left Kronecker factor:  U_L @ diag(s_L) @ V_L^T
        # Using matrix_exp (not cayley) for the orthogonal map to avoid
        # singularity issues in torch.linalg.solve that cayley can hit.
        # use_trivialization=True ensures the initial weight IS the random
        # orthogonal matrix we set (Q₀ @ exp(0) = Q₀) and that small
        # parameter updates ≈ small rotations from Q₀.
        self.u_left = nn.Linear(left_size, left_size, bias=False, dtype=torch.float32)
        self.u_left.weight.data = _random_orthogonal(left_size)
        self.u_left = nn.utils.parametrizations.orthogonal(
            self.u_left, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.v_left = nn.Linear(left_size, left_size, bias=False, dtype=torch.float32)
        self.v_left.weight.data = _random_orthogonal(left_size)
        self.v_left = nn.utils.parametrizations.orthogonal(
            self.v_left, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.diag_left = nn.Parameter(torch.ones(left_size, dtype=torch.float32))

        # Right Kronecker factor:  U_R @ diag(s_R) @ V_R^T
        self.u_right = nn.Linear(right_size, right_size, bias=False, dtype=torch.float32)
        self.u_right.weight.data = _random_orthogonal(right_size)
        self.u_right = nn.utils.parametrizations.orthogonal(
            self.u_right, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.v_right = nn.Linear(right_size, right_size, bias=False, dtype=torch.float32)
        self.v_right.weight.data = _random_orthogonal(right_size)
        self.v_right = nn.utils.parametrizations.orthogonal(
            self.v_right, orthogonal_map="matrix_exp", use_trivialization=True,
        )
        self.diag_right = nn.Parameter(torch.ones(right_size, dtype=torch.float32))

        # Optional per-channel diagonal scaling
        self.add_diag = add_diag
        self.use_diag = True
        if add_diag:
            self.diag_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))

        self._eval_mode = False

    def forward(self, x: torch.Tensor, inv_t: bool = False) -> torch.Tensor:
        """Apply forward (*inv_t=False*) or inverse (*inv_t=True*) transform.

        All computation is done in float32 to prevent overflow/NaN in float16
        AMP contexts (diag_scale can have large values after init_diag_scale,
        which would overflow float16 max ~65504).
        """
        orig_dtype = x.dtype
        x = x.float()

        if self.add_diag and self.use_diag:
            _ds = self.diag_scale.abs().clamp(min=1e-8)
            x = x / _ds if inv_t else x * _ds

        if not self._eval_mode:
            _dl = self.diag_left.abs().clamp(min=1e-6)
            _dr = self.diag_right.abs().clamp(min=1e-6)
            dl = 1.0 / _dl if inv_t else _dl
            dr = 1.0 / _dr if inv_t else _dr
            mat_l = self.u_left.weight @ torch.diag(dl) @ self.v_left.weight.T
            mat_r = self.u_right.weight @ torch.diag(dr) @ self.v_right.weight.T
        else:
            if inv_t:
                mat_l, mat_r = self.matrix_left_inv, self.matrix_right_inv
            else:
                mat_l, mat_r = self.matrix_left, self.matrix_right

        return _kronecker_matmul(x, mat_l, mat_r).to(orig_dtype)

    def to_eval_mode(self) -> None:
        """Pre-compute and cache forward / inverse / transpose matrices, free SVD params."""
        if self._eval_mode:
            return
        with torch.no_grad():
            _dl = self.diag_left.abs().clamp(min=1e-6)
            _dr = self.diag_right.abs().clamp(min=1e-6)
            mat_l = self.u_left.weight @ torch.diag(_dl) @ self.v_left.weight.T
            mat_r = self.u_right.weight @ torch.diag(_dr) @ self.v_right.weight.T
            mat_l_inv = self.u_left.weight @ torch.diag(1.0 / _dl) @ self.v_left.weight.T
            mat_r_inv = self.u_right.weight @ torch.diag(1.0 / _dr) @ self.v_right.weight.T
            # L^T = V @ D @ U^T  (used in reparameterize to cancel Kron^{-T})
            mat_l_T = self.v_left.weight @ torch.diag(_dl) @ self.u_left.weight.T
            mat_r_T = self.v_right.weight @ torch.diag(_dr) @ self.u_right.weight.T
        self.matrix_left = nn.Parameter(mat_l, requires_grad=False)
        self.matrix_right = nn.Parameter(mat_r, requires_grad=False)
        self.matrix_left_inv = nn.Parameter(mat_l_inv, requires_grad=False)
        self.matrix_right_inv = nn.Parameter(mat_r_inv, requires_grad=False)
        self.matrix_left_T = nn.Parameter(mat_l_T, requires_grad=False)
        self.matrix_right_T = nn.Parameter(mat_r_T, requires_grad=False)
        del self.u_left, self.v_left, self.diag_left
        del self.u_right, self.v_right, self.diag_right
        self._eval_mode = True

    def apply_kron_transpose(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Kron^T = kron(V_L D_L U_L^T, V_R D_R U_R^T) to x (no diag_scale).

        Used in reparameterize() to cancel the Kron^{-T} already folded into the
        weight, so that the stored weight = w / diag (correct for strip-mode inference
        where Kron is no longer applied to activations).
        """
        orig_dtype = x.dtype
        x = x.float()
        if not self._eval_mode:
            _dl = self.diag_left.abs().clamp(min=1e-6)
            _dr = self.diag_right.abs().clamp(min=1e-6)
            mat_l = self.v_left.weight @ torch.diag(_dl) @ self.u_left.weight.T
            mat_r = self.v_right.weight @ torch.diag(_dr) @ self.u_right.weight.T
        else:
            mat_l, mat_r = self.matrix_left_T, self.matrix_right_T
        return _kronecker_matmul(x, mat_l, mat_r).to(orig_dtype)


# =========================================================================
# Part 3 — FlatQuantLinear
# =========================================================================

class FlatQuantLinear(nn.Module):
    """Linear layer augmented with FlatQuant transform and fake quantisation.

    Wraps an existing ``nn.Linear``.  During calibration::

        W' = T⁻¹(W)              # inverse transform on weights
        W' = clip(W')             # optional LWC
        W_q = fake_quant(W')      # weight quantisation
        x_q = fake_quant(x)       # activation quantisation
        y   = x_q @ W_q^T + bias

    After ``reparameterize()``, the transform is folded into weights
    permanently; only the activation quantiser stays active at eval time.
    """

    def __init__(
        self,
        linear: nn.Linear,
        w_bits: int = 8,
        a_bits: int = 8,
        lwc: bool = False,
        lac: bool = False,
        adc_config: dict | None = None,
    ):
        super().__init__()
        self.linear = linear
        self.w_quantizer = _WeightQuantizer(bits=w_bits)
        self.a_quantizer = _ActivationQuantizer(bits=a_bits, lac=lac)
        self.lwc = lwc
        self._adc_config = dict(adc_config) if adc_config is not None else None
        self._reparameterized = False  # set True after reparameterize(); skips weight transform
        # Std of multiplicative Gaussian noise injected on the pre-ADC partial sum
        # during ADC-aware calibration (Stage B). 0.0 = clean (default).
        self._adc_noise_std = 0.0
        # Penalty attrs — training-only, not part of adc_config
        self._penalty_lambda_clip    = 0.0
        self._penalty_lambda_dead    = 0.0
        self._penalty_clip_margin    = 1.0
        self._penalty_dead_threshold = 1.0
        self._penalty_enabled        = False
        # Last computed penalties (mean over tiles, set during forward)
        self._last_clip_penalty: torch.Tensor | None = None
        self._last_dead_penalty: torch.Tensor | None = None
        # Band-occupancy penalty: encourages z-mass into (tau_lo, tau_hi)
        # L_band = 1 - E[σ(β(|z|−τ_lo)) · σ(β(τ_hi−|z|))]
        self._band_enabled      = False
        self._band_lambda       = 0.0
        self._band_tau_lo       = 1.0
        self._band_tau_hi       = 64.0
        self._band_beta         = 5.0
        self._band_topk_frac    = 0.2   # top-k% worst tiles by band loss
        self._last_band_penalty: torch.Tensor | None = None
        # Bin-center penalty: cos²(π·z) is minimised at half-integer z (bin centres)
        # and maximised at integer z (bin boundaries). Adding this as a loss term
        # encourages y_int to land in the centre of ADC bins, reducing floor-rounding error.
        self._penalty_lambda_center: float = 0.0
        self._last_center_penalty: torch.Tensor | None = None
        # PACT-style learnable activation range for ADC path.
        # alpha_adc = softplus(raw_alpha_adc) + eps — a fixed clip threshold
        # replacing per-token amax in _train_forward_adc.
        # None when adc_config is None (non-ADC path).
        self.raw_alpha_adc: nn.Parameter | None = None
        self._alpha_adc_initialized = False
        # Per-tile xi capture for post-training alpha calibration (see calibrate_flat_quant).
        self._alpha_calib_mode: bool = False
        self._alpha_calib_tiles: list = []   # list of lists: [tile_idx][batch]
        if adc_config is not None:
            # Per-tile alpha: one PACT threshold per input tile.
            # Different tiles see different activation distributions (outlier features
            # concentrate in specific dimensions), so a single scalar alpha causes
            # some tiles to have all-saturated codes (alpha too small) or all-dead
            # codes (alpha too large).  Per-tile alpha fixes this.
            _mvm_lim = adc_config.get("mvm_limit", 256)
            _in_f = linear.weight.shape[1]
            _ti = _in_f
            while _ti > _mvm_lim and _ti % 2 == 0:
                _ti //= 2
            _nt = max(1, _in_f // _ti)
            # Initialize to large value (softplus(100) ≈ 100) so PACT has no effect
            # during transform training — behaviour is identical to per-token ADC.
            # The real per-tile thresholds are calibrated post-training from actual
            # transformed activation statistics (see calibrate_flat_quant step d5).
            # requires_grad=False: alpha is NOT optimised jointly with transforms;
            # learning alpha under the PACT loss distorts the Kronecker transforms.
            self.raw_alpha_adc = nn.Parameter(
                torch.full((_nt,), 100.0), requires_grad=False
            )
        if lwc:
            out_features = linear.weight.shape[0]
            self.clip_factor_w_max = nn.Parameter(
                torch.full((out_features, 1), 4.0), requires_grad=True,
            )
            self.clip_factor_w_min = nn.Parameter(
                torch.full((out_features, 1), 4.0), requires_grad=True,
            )
            self.sigmoid = nn.Sigmoid()

    def _apply_wclip(self, weight: torch.Tensor) -> torch.Tensor:
        wmin = weight.min(dim=1, keepdim=True).values
        wmax = weight.max(dim=1, keepdim=True).values
        wmax = wmax * self.sigmoid(self.clip_factor_w_max)
        wmin = wmin * self.sigmoid(self.clip_factor_w_min)
        return torch.clamp(weight, min=wmin, max=wmax)

    def init_alpha_adc(self, act_stats: torch.Tensor) -> None:
        """Initialise raw_alpha_adc from percentile of activation magnitudes.

        Deprecated: per-tile alpha is now calibrated post-training inside
        calibrate_flat_quant (step d5) from actual transformed xi statistics.
        This method is kept for compatibility but is not called by the pipeline.
        """
        if self.raw_alpha_adc is None:
            return
        p50 = torch.quantile(act_stats.float(), 0.50).clamp(min=1e-3)
        raw = torch.log(torch.expm1(p50)).clamp(min=-5.0, max=5.0)
        self.raw_alpha_adc.data.fill_(raw.item())
        self._alpha_adc_initialized = True

    def ori_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Original FP forward — no transform, no quantisation."""
        return self.linear(x)

    def train_forward(
        self,
        x: torch.Tensor,
        qa_trans: KroneckerTransform | None = None,
    ) -> torch.Tensor:
        """Quantised forward with optional transform (calibration path).

        When ``self._reparameterized`` is True (after reparameterize()), the
        weight transform is already baked in and the Kronecker transform is
        applied to activations at a higher level — just delegate to self.linear
        directly (which may be nn.Linear or TiledLinearADC after ADC conversion).

        When ``self._adc_config`` is set, simulates the full
        TiledLinearADC pipeline (integer MVM + ADC floor/clamp) so the
        Kronecker transforms learn to minimise ADC quantisation error.
        Otherwise falls back to simple INT8 fake-quant.
        """
        if self._reparameterized:
            return self.linear(x)

        if self._adc_config is not None:
            return self._train_forward_adc(x, qa_trans)

        weight = self.linear.weight.data
        if qa_trans is not None:
            weight = qa_trans(weight, inv_t=True)
        if self.lwc:
            weight = self._apply_wclip(weight)
        self.w_quantizer.find_params(weight)
        weight = self.w_quantizer(weight)
        x = self.a_quantizer(x)
        return F.linear(x, weight.to(x.dtype), self.linear.bias)

    def _train_forward_adc(
        self,
        x: torch.Tensor,
        qa_trans: KroneckerTransform | None = None,
    ) -> torch.Tensor:
        """ADC-aware forward: mirrors TiledLinearADC tile-by-tile.

        Steps per tile (matching QATLinearADC.forward):
          1. Quantize activations → integer codes
          2. Quantize weights → integer codes (per output channel)
          3. Integer MVM in code domain
          4. ADC quantization: floor(y / Δ).clamp(na, pa) * Δ  (Eq 2-3); with
             adc_config["midpoint"] non-saturated codes read (q + 0.5) * Δ
          5. Dequantize: multiply by activation and weight scales
        """
        cfg = self._adc_config
        bx: int = cfg["bx"]
        bw: int = cfg["bw"]
        ba: int = cfg["ba"]
        k: int  = cfg["k"]
        mvm_limit: int = cfg["mvm_limit"]
        signed: bool   = cfg.get("signed_activations", True)
        # Tiled INT-only reference: keep tiling, integer codes, and the integer
        # MVM, but skip the floor_ste/clamp ADC step so the transforms are
        # calibrated without a converter (matches TiledLinearADC bypass_adc).
        bypass_floor: bool = cfg.get("bypass_floor_ste", False)
        # Midpoint reconstruction: non-saturated codes dequantize at
        # (q + 0.5) * delta, as TiledLinearADC does after set_adc_midpoint(True),
        # so transforms trained with --adc_midpoint see the converter they run
        # with. Saturated edge codes keep their edge value.
        midpoint: bool = cfg.get("midpoint", False)

        # Quantization bounds (matching QATLinearADC)
        if signed:
            qmax_x = 2 ** (bx - 1) - 1
            qmin_x = -(2 ** (bx - 1))
        else:
            qmax_x = 2 ** bx - 1
            qmin_x = 0
        act_levels = float(qmax_x)  # 127 (signed) or 255 (unsigned)

        qmax_w = 2 ** (bw - 1) - 1
        qmin_w = -(2 ** (bw - 1))
        w_levels = float(qmax_w)    # 127

        na = -(2 ** (ba - 1))
        pa = 2 ** (ba - 1) - 1

        # Tiling — same logic as TiledLinearADC.__init__
        in_features = self.linear.in_features
        tile_in = in_features
        while tile_in > mvm_limit and tile_in % 2 == 0:
            tile_in //= 2
        n_tiles = in_features // tile_in

        # ADC step size (Eq. 3 from paper)
        delta = 2.0 * tile_in * act_levels * w_levels / (float(2 ** ba) * k)

        # Get (optionally transformed) weight in float32
        weight = self.linear.weight.data
        if qa_trans is not None:
            weight = qa_trans(weight, inv_t=True)
        if self.lwc:
            weight = self._apply_wclip(weight)
        w_f32 = weight.float()

        x_f32 = x.float()
        orig_shape = x_f32.shape
        x2d = x_f32.reshape(-1, in_features)                # [B, in_features]

        y2d = torch.zeros(
            x2d.shape[0], self.linear.out_features,
            device=x2d.device, dtype=x2d.dtype,
        )

        # Penalty accumulators — initialised on the same device as x
        clip_acc = x2d.new_zeros(()).float()
        dead_acc = x2d.new_zeros(()).float()
        center_acc = x2d.new_zeros(()).float()
        band_tile_losses: list[torch.Tensor] = []   # one scalar per tile, for top-k selection
        n_tiles_eff = 0

        for i in range(n_tiles):
            xi = x2d[:, i * tile_in:(i + 1) * tile_in]     # [B, tile_in]
            wi = w_f32[:, i * tile_in:(i + 1) * tile_in]   # [out, tile_in]

            # Capture per-tile xi for post-training alpha calibration.
            # xi here is the TRANSFORMED activation (after ln_trans / up_gate_trans),
            # which is exactly what PACT should clip at inference.
            if self._alpha_calib_mode:
                if not self._alpha_calib_tiles:
                    self._alpha_calib_tiles = [[] for _ in range(n_tiles)]
                if len(self._alpha_calib_tiles[i]) < 4:   # keep up to 4 batches
                    self._alpha_calib_tiles[i].append(xi.detach().float().cpu())

            # Per-channel weight quantization for this tile
            s_wi = wi.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / w_levels
            code_wi = round_ste(wi / s_wi).clamp(qmin_w, qmax_w)

            # Per-token amax — identical to E2 baseline.
            # PACT (raw_alpha_adc) is applied ONLY at inference via TiledLinearADC.
            # Using PACT here during training distorts transform learning:
            #   alpha=large → s_xi fixed & large → codes≈0 → transforms learn
            #     extreme weight distributions to compensate (bypass PPL → ∞)
            #   alpha=p50   → clips 50% of activations → transforms adapt to
            #     PACT loss landscape, incompatible with INT8 bypass path
            # Per-tile PACT alpha is calibrated post-training (step d5) and
            # applied at inference only via TiledLinearADC.set_alpha_adc.
            s_xi = xi.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / act_levels
            code_xi = round_ste(xi / s_xi).clamp(qmin_x, qmax_x)

            # Integer MVM → ADC quantization (Eq. 2-3)
            # y_int can reach tile_in * 127^2 ≈ 4M, which overflows float16
            # (~65504) when running under float16 autocast.  Force float32.
            _dev_type = "cuda" if code_xi.is_cuda else "cpu"
            with torch.amp.autocast(device_type=_dev_type, enabled=False):
                y_int = F.linear(code_xi.float(), code_wi.float())       # [B, out], float32
            if self._adc_noise_std > 0.0:
                # Multiplicative Gaussian noise on the pre-ADC partial sum, mirroring
                # TiledLinearADC inference: y = y_int * N(1, std^2). Kept in the graph
                # (differentiable) so the transforms get the stochastic gradient of
                # E_eps[MSE(noisy ADC, FP)]; floor_ste below handles the non-diff floor.
                noise = torch.randn_like(y_int) * self._adc_noise_std + 1.0
                y_int = y_int * noise
            if bypass_floor:
                y_adc = y_int
            else:
                codes = floor_ste(y_int / delta).clamp(na, pa)           # [B, out]
                if midpoint:
                    inside = (codes > na) & (codes < pa)
                    codes = codes + 0.5 * inside.to(codes.dtype)
                y_adc = codes * delta

            # Accumulate penalties (only when enabled)
            if self._penalty_enabled or self._band_enabled or self._penalty_lambda_center > 0:
                z = y_int / delta   # normalised ADC input, same shape as y_int
                if self._penalty_enabled:
                    clip_acc = clip_acc + F.relu(z.abs() - (float(pa) - self._penalty_clip_margin)).pow(2).mean()
                    dead_acc = dead_acc + F.relu(self._penalty_dead_threshold - z.abs()).mean()
                if self._penalty_lambda_center > 0:
                    # cos²(π·z): max at bin boundaries (integer z), min at bin centres (half-integer z).
                    # Minimising this loss pushes z toward bin centres → less floor-rounding error.
                    # Mask out near-clip zone where the penalty conflicts with clipping constraint.
                    _mask = (z.abs() < float(pa) - 1.0).detach().float()
                    center_acc = center_acc + (torch.cos(math.pi * z).pow(2) * _mask).mean()
                if self._band_enabled:
                    # per-tile loss stored for top-k selection after loop
                    z_abs = z.abs()
                    in_band = (torch.sigmoid(self._band_beta * (z_abs - self._band_tau_lo))
                               * torch.sigmoid(self._band_beta * (self._band_tau_hi - z_abs)))
                    band_tile_losses.append(1.0 - in_band.mean())
                n_tiles_eff += 1

            # Dequantize: s_xi [B,1] × s_wi.T [out] → [B, out]
            y2d = y2d + y_adc * s_xi * s_wi.squeeze(1)

        # Store per-tile mean penalties for the training loop
        self._last_clip_penalty = clip_acc / max(n_tiles_eff, 1)
        self._last_dead_penalty = dead_acc / max(n_tiles_eff, 1)
        self._last_center_penalty = center_acc / max(n_tiles_eff, 1)
        if band_tile_losses:
            stacked = torch.stack(band_tile_losses)          # [n_tiles]
            k = max(1, int(len(stacked) * self._band_topk_frac))
            # topk returns the k largest values (= worst tiles)
            self._last_band_penalty = stacked.topk(k).values.mean()
        else:
            self._last_band_penalty = x2d.new_zeros(()).float()

        y = y2d.reshape(*orig_shape[:-1], self.linear.out_features)
        if self.linear.bias is not None:
            y = y + self.linear.bias
        return y.to(x.dtype)

    def reparameterize(
        self, qa_trans: KroneckerTransform | None = None,
    ) -> None:
        """Fold transform + clipping into weights permanently.

        Stores W_stored = clip(w / diag @ Kron^{-T}) — matching the official
        FlatQuant approach.  The Kronecker transform is still applied to
        activations at inference time (via up_gate_trans / ln_trans in the
        MLP/Attention wrappers), so the full product is correct:

            (x * D @ Kron) @ (W/D @ Kron^{-T})^T = x @ W^T  ✓

        After this call, _reparameterized=True makes train_forward() bypass
        all weight transforms and delegate directly to self.linear (which may
        later be replaced by TiledLinearADC by the ADC converter).
        """
        weight = self.linear.weight.data
        ori_dtype = weight.dtype
        weight = weight.to(torch.float64)
        if qa_trans is not None:
            weight = qa_trans(weight, inv_t=True)  # w / diag @ Kron^{-T}
        if self.lwc:
            weight = self._apply_wclip(weight)
        self.linear.weight.data = weight.to(ori_dtype)
        self._reparameterized = True


# =========================================================================
# Part 4 — LLaMA Module Wrappers
# =========================================================================
#
# We delegate the actual computation (RoPE, attention math, etc.) to the
# original HuggingFace modules, making this code compatible across
# different transformers versions.  Only the linear projections are
# intercepted for transform + quantisation.
# =========================================================================


class FlatQuantLlamaMLP(nn.Module):
    """LLaMA MLP wrapped with FlatQuant transforms.

    Transforms
    ----------
    up_gate_trans : shared by gate_proj and up_proj
    down_trans    : applied before down_proj

    Data flow during calibration (_ori_mode=False)::

        x → up_gate_trans(x) → gate_proj(x', T) → act_fn ─┐
                               → up_proj(x', T)  ──────────× → intermediate
        intermediate → down_trans(intermediate) → down_proj(x'', T) → output
    """

    def __init__(
        self, mlp: nn.Module, w_bits: int, a_bits: int,
        add_diag: bool, lwc: bool, lac: bool,
        adc_config: dict | None = None,
    ):
        super().__init__()
        self._orig_mlp_cls = type(mlp)
        self._orig_mlp_attrs = {
            name: getattr(mlp, name)
            for name in ("config", "hidden_size", "intermediate_size")
            if hasattr(mlp, name)
        }
        self.act_fn = mlp.act_fn

        self.gate_proj = FlatQuantLinear(mlp.gate_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.up_proj   = FlatQuantLinear(mlp.up_proj,   w_bits, a_bits, lwc, lac, adc_config)
        self.down_proj = FlatQuantLinear(mlp.down_proj, w_bits, a_bits, lwc, lac, adc_config)

        in_dim = mlp.up_proj.weight.shape[1]
        intermediate_dim = mlp.down_proj.weight.shape[1]

        self.up_gate_trans = KroneckerTransform(in_dim, add_diag=add_diag)
        self.down_trans = KroneckerTransform(intermediate_dim, add_diag=add_diag)

        self._ori_mode = False
        self._collect_smax = add_diag
        if self._collect_smax:
            self._up_smax = torch.ones(in_dim, device="cpu") * 1e-5
            self._down_smax = torch.ones(intermediate_dim, device="cpu") * 1e-5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._ori_mode:
            return self._ori_forward(x)
        return self._trans_forward(x)

    def _ori_forward(self, x: torch.Tensor) -> torch.Tensor:
        """FP forward — collects activation statistics for diagonal init."""
        if self._collect_smax and hasattr(self, "_up_smax"):
            self._up_smax = torch.maximum(
                self._up_smax.to(x.device),
                x.reshape(-1, x.shape[-1]).abs().amax(dim=0).detach(),
            )
        gate = self.act_fn(self.gate_proj.ori_forward(x))
        up = self.up_proj.ori_forward(x)
        intermediate = gate * up
        if self._collect_smax and hasattr(self, "_down_smax"):
            self._down_smax = torch.maximum(
                self._down_smax.to(intermediate.device),
                intermediate.reshape(-1, intermediate.shape[-1]).abs().amax(dim=0).detach(),
            )
        return self.down_proj.ori_forward(intermediate)

    def _trans_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Quantised forward with transforms."""
        x_ts = self.up_gate_trans(x)
        gate = self.act_fn(self.gate_proj.train_forward(x_ts, qa_trans=self.up_gate_trans))
        up = self.up_proj.train_forward(x_ts, qa_trans=self.up_gate_trans)
        intermediate = gate * up
        x_ts2 = self.down_trans(intermediate)
        return self.down_proj.train_forward(x_ts2, qa_trans=self.down_trans)

    def init_diag_scale(self, alpha: float = 0.5) -> None:
        """SmoothQuant-style diagonal init from activation / weight stats."""
        if not hasattr(self, "_up_smax"):
            return
        up_w = torch.cat([
            self.up_proj.linear.weight, self.gate_proj.linear.weight,
        ], dim=0).abs().amax(dim=0)
        down_w = self.down_proj.linear.weight.abs().amax(dim=0)
        eps = 1e-5
        self.up_gate_trans.diag_scale.data = (
            up_w.pow(1 - alpha) / self._up_smax.to(up_w.device).pow(alpha)
        ).clamp(min=eps)
        self.down_trans.diag_scale.data = (
            down_w.pow(1 - alpha) / self._down_smax.to(down_w.device).pow(alpha)
        ).clamp(min=eps)
        del self._up_smax, self._down_smax
        self._collect_smax = False

    def reparameterize(self) -> None:
        """Fold transforms into projection weights permanently."""
        self.up_gate_trans.to_eval_mode()
        self.down_trans.to_eval_mode()
        self.gate_proj.reparameterize(qa_trans=self.up_gate_trans)
        self.up_proj.reparameterize(qa_trans=self.up_gate_trans)
        self.down_proj.reparameterize(qa_trans=self.down_trans)
        # Absorb down_trans diagonal into up_proj weights so the
        # downstream intermediate tensor is already scaled.
        if self.down_trans.add_diag:
            w = self.up_proj.linear.weight
            ori_dtype = w.dtype
            w = w.to(torch.float64).T.mul(
                self.down_trans.diag_scale.to(torch.float64),
            ).T
            self.up_proj.linear.weight.data = w.to(ori_dtype)
            self.down_trans.use_diag = False


class _QuantProjectionWrapper(nn.Module):
    """Temporary drop-in for ``nn.Linear`` during attention calibration.

    Routes the forward call through ``FlatQuantLinear.train_forward``,
    applying both the inverse transform to weights and fake quantisation.
    Used to monkey-patch the original attention module's projections.
    """

    def __init__(
        self,
        fq_linear: FlatQuantLinear,
        qa_trans: KroneckerTransform | None = None,
    ):
        super().__init__()
        self._fq = fq_linear
        self._qa = qa_trans

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._fq.train_forward(x, qa_trans=self._qa)


class FlatQuantLlamaAttention(nn.Module):
    """LLaMA self-attention wrapped with FlatQuant transforms.

    Design: instead of re-implementing the full attention forward (which is
    HuggingFace-version-specific), we keep the original attention module
    and delegate to it.  Only the linear projections are intercepted.

    Transform
    ---------
    ln_trans : shared by q_proj, k_proj, v_proj (applied after LayerNorm)

    Modes
    -----
    _ori_mode = True  (FP reference)
        Collects activation statistics, delegates to ``_orig_attn`` as-is.

    _ori_mode = False (quantised training)
        1. Apply ``ln_trans`` to hidden_states (forward transform)
        2. Temporarily replace q/k/v/o projections with quantised wrappers
        3. Call ``_orig_attn.forward(...)``  (handles RoPE, masking, etc.)
        4. Restore original projections
    """

    def __init__(
        self, attn: nn.Module, w_bits: int, a_bits: int,
        add_diag: bool, lwc: bool, lac: bool,
        adc_config: dict | None = None,
    ):
        super().__init__()
        self._orig_attn = attn
        in_dim = attn.q_proj.weight.shape[1]

        self.q_proj = FlatQuantLinear(attn.q_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.k_proj = FlatQuantLinear(attn.k_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.v_proj = FlatQuantLinear(attn.v_proj, w_bits, a_bits, lwc, lac, adc_config)
        self.o_proj = FlatQuantLinear(attn.o_proj, w_bits, a_bits, lwc, lac, adc_config)

        self.ln_trans = KroneckerTransform(in_dim, add_diag=add_diag)

        self._ori_mode = False
        self._collect_smax = add_diag
        if self._collect_smax:
            self._ln_smax = torch.ones(in_dim, device="cpu") * 1e-5

    def forward(self, *args, **kwargs):
        """Dispatch to FP or quantised path based on ``_ori_mode``."""
        if self._ori_mode:
            return self._ori_forward(*args, **kwargs)
        return self._train_forward(*args, **kwargs)

    def _ori_forward(self, *args, **kwargs):
        """FP reference path: collect activation stats, delegate to original."""
        hs = args[0] if args else kwargs.get("hidden_states")
        if hs is not None and self._collect_smax and hasattr(self, "_ln_smax"):
            self._ln_smax = torch.maximum(
                self._ln_smax.to(hs.device),
                hs.reshape(-1, hs.shape[-1]).abs().amax(dim=0).detach(),
            )
        return self._orig_attn(*args, **kwargs)

    def _train_forward(self, *args, **kwargs):
        """Quantised training path via projection swapping."""
        # 1. Apply forward transform to hidden_states
        if args:
            args = (self.ln_trans(args[0]),) + args[1:]
        elif "hidden_states" in kwargs:
            kwargs["hidden_states"] = self.ln_trans(kwargs["hidden_states"])

        # 2. Swap projections → quantised wrappers, call, restore
        saved = (
            self._orig_attn.q_proj,
            self._orig_attn.k_proj,
            self._orig_attn.v_proj,
            self._orig_attn.o_proj,
        )
        try:
            self._orig_attn.q_proj = _QuantProjectionWrapper(self.q_proj, self.ln_trans)
            self._orig_attn.k_proj = _QuantProjectionWrapper(self.k_proj, self.ln_trans)
            self._orig_attn.v_proj = _QuantProjectionWrapper(self.v_proj, self.ln_trans)
            self._orig_attn.o_proj = _QuantProjectionWrapper(self.o_proj, None)
            return self._orig_attn(*args, **kwargs)
        finally:
            (
                self._orig_attn.q_proj,
                self._orig_attn.k_proj,
                self._orig_attn.v_proj,
                self._orig_attn.o_proj,
            ) = saved

    def init_diag_scale(self, alpha: float = 0.5) -> None:
        """SmoothQuant-style diagonal init from activation / weight stats."""
        if not hasattr(self, "_ln_smax"):
            return
        qkv_w = torch.cat([
            self.q_proj.linear.weight,
            self.k_proj.linear.weight,
            self.v_proj.linear.weight,
        ], dim=0).abs().amax(dim=0)
        eps = 1e-5
        self.ln_trans.diag_scale.data = (
            qkv_w.pow(1 - alpha) / self._ln_smax.to(qkv_w.device).pow(alpha)
        ).clamp(min=eps)
        del self._ln_smax
        self._collect_smax = False

    def reparameterize(self) -> None:
        """Fold transforms into projection weights permanently."""
        self.ln_trans.to_eval_mode()
        self.q_proj.reparameterize(qa_trans=self.ln_trans)
        self.k_proj.reparameterize(qa_trans=self.ln_trans)
        self.v_proj.reparameterize(qa_trans=self.ln_trans)
        self.o_proj.reparameterize()


# =========================================================================
# Part 5 — Model-Level Operations
# =========================================================================

def get_decoder_backbone(model: nn.Module) -> nn.Module:
    """Return the Hugging Face decoder backbone containing ``layers``.

    Llama, Qwen2/2.5, OLMo-HF, and TinyLlama expose the decoder as
    ``model.model``. Direct decoder modules with a top-level ``layers``
    container are accepted as well.
    """
    backbone = getattr(model, "model", None)
    if backbone is None or not hasattr(backbone, "layers"):
        backbone = model if hasattr(model, "layers") else None
    if backbone is None:
        model_type = getattr(getattr(model, "config", None), "model_type", type(model).__name__)
        raise ValueError(
            f"Unsupported decoder layout for {model_type!r}: "
            "expected model.model.layers or model.layers"
        )
    return backbone


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the decoder layer container for a supported causal LM."""
    layers = get_decoder_backbone(model).layers
    if not isinstance(layers, (nn.ModuleList, list, tuple)) or len(layers) == 0:
        raise ValueError("Unsupported decoder layout: decoder layers must be non-empty")
    return layers


def validate_model_layout(model: nn.Module) -> dict:
    """Validate the shared gated-decoder layout required by FlatQuant.

    The selected Llama, Qwen2.5, OLMo-HF, and TinyLlama checkpoints all use
    q/k/v/o attention projections and gate/up/down SwiGLU projections. Their
    attention implementations remain untouched and are called through the
    original Hugging Face module.
    """
    layers = get_decoder_layers(model)
    required_layer = ("self_attn", "mlp", "input_layernorm", "post_attention_layernorm")
    required_attn = ("q_proj", "k_proj", "v_proj", "o_proj")
    required_mlp = ("gate_proj", "up_proj", "down_proj", "act_fn")

    for index, layer in enumerate(layers):
        missing_layer = [name for name in required_layer if not hasattr(layer, name)]
        if missing_layer:
            raise ValueError(f"Layer {index} is missing required modules: {missing_layer}")

        missing_attn = [name for name in required_attn if not hasattr(layer.self_attn, name)]
        if missing_attn:
            raise ValueError(f"Layer {index} attention is missing projections: {missing_attn}")

        missing_mlp = [name for name in required_mlp if not hasattr(layer.mlp, name)]
        if missing_mlp:
            raise ValueError(f"Layer {index} MLP is missing components: {missing_mlp}")

        for name in required_attn:
            projection = getattr(layer.self_attn, name)
            if not isinstance(projection, nn.Linear):
                raise ValueError(
                    f"Layer {index} attention.{name} must be nn.Linear before wrapping, "
                    f"got {type(projection).__name__}"
                )
        for name in ("gate_proj", "up_proj", "down_proj"):
            projection = getattr(layer.mlp, name)
            if not isinstance(projection, nn.Linear):
                raise ValueError(
                    f"Layer {index} mlp.{name} must be nn.Linear before wrapping, "
                    f"got {type(projection).__name__}"
                )

    model_type = getattr(getattr(model, "config", None), "model_type", type(model).__name__)
    return {
        "model_type": model_type,
        "num_layers": len(layers),
        "attention_class": type(layers[0].self_attn).__name__,
        "mlp_class": type(layers[0].mlp).__name__,
        "affine_input_norm": getattr(layers[0].input_layernorm, "weight", None) is not None,
        "affine_post_attention_norm": (
            getattr(layers[0].post_attention_layernorm, "weight", None) is not None
        ),
    }


def apply_flatquant_to_model(
    model: nn.Module,
    w_bits: int = 8,
    a_bits: int = 8,
    add_diag: bool = True,
    lwc: bool = True,
    lac: bool = True,
    adc_config: dict | None = None,
) -> nn.Module:
    """Replace compatible gated-decoder attention and MLP modules.

    Args:
        adc_config: When provided, ``train_forward`` simulates the full
            ADC pipeline (tiled integer MVM + ``floor_ste`` + delta clamp)
            instead of simple INT8 fake-quant.  Expected keys::

                {bx, bw, ba, k, mvm_limit, signed_activations}

            Optional ``bypass_floor_ste=True`` keeps the tiled integer MVM
            but skips the floor/clamp, giving a converter-free calibration.
            Optional ``midpoint=True`` dequantizes non-saturated codes at the
            bin centre, (q + 0.5) * delta, matching
            ``TiledLinearADC.set_adc_midpoint(True)`` at inference.
    """
    layout = validate_model_layout(model)
    logger.info(
        "FlatQuant layout: model_type=%s, layers=%d, attention=%s, mlp=%s, "
        "affine_norms=(%s, %s)",
        layout["model_type"],
        layout["num_layers"],
        layout["attention_class"],
        layout["mlp_class"],
        layout["affine_input_norm"],
        layout["affine_post_attention_norm"],
    )
    layers = get_decoder_layers(model)
    for i in tqdm(range(len(layers)), desc="Applying FlatQuant wrappers"):
        layer = layers[i]
        layers[i].self_attn = FlatQuantLlamaAttention(
            layer.self_attn, w_bits, a_bits, add_diag, lwc, lac, adc_config,
        )
        layers[i].mlp = FlatQuantLlamaMLP(
            layer.mlp, w_bits, a_bits, add_diag, lwc, lac, adc_config,
        )
    return model


def reparameterize_model(model: nn.Module) -> nn.Module:
    """Fold all FlatQuant transforms into model weights and LayerNorm.

    After this the model still carries FlatQuant wrappers, but their
    transforms are effectively identity.  Call ``strip_flatquant_wrappers``
    next to remove the wrappers entirely.
    """
    for layer in get_decoder_layers(model):
        attn = layer.self_attn
        mlp = layer.mlp

        if isinstance(attn, FlatQuantLlamaAttention):
            attn.reparameterize()
            if attn.ln_trans.add_diag:
                _reparameterize_ln(layer.input_layernorm, attn.ln_trans)
        if isinstance(mlp, FlatQuantLlamaMLP):
            mlp.reparameterize()
            if mlp.up_gate_trans.add_diag:
                _reparameterize_ln(layer.post_attention_layernorm, mlp.up_gate_trans)
    return model


def _reparameterize_ln(ln: nn.Module, trans: KroneckerTransform) -> None:
    """Absorb diagonal scaling into an affine norm when possible.

    OLMo uses a non-affine LayerNorm. In that case the learned diagonal must
    stay active inside ``KroneckerTransform``; this is algebraically equivalent
    to absorbing it into an affine norm weight.
    """
    weight = getattr(ln, "weight", None)
    if weight is None:
        logger.info(
            "Keeping FlatQuant diagonal active for non-affine norm %s",
            type(ln).__name__,
        )
        return

    w = weight.data
    ori_dtype = w.dtype
    weight.data = (w.to(torch.float64) * trans.diag_scale.to(torch.float64)).to(ori_dtype)
    trans.use_diag = False


def strip_flatquant_wrappers(model: nn.Module) -> nn.Module:
    """Remove FlatQuant wrappers, restoring plain ``nn.Linear`` layers.

    **Must** be called after ``reparameterize_model()`` so the learned
    transforms are already folded into weights.
    """
    for layer in get_decoder_layers(model):
        # --- Attention: put original attn back with reparameterised projs ---
        attn_wrapper = layer.self_attn
        if isinstance(attn_wrapper, FlatQuantLlamaAttention):
            orig = attn_wrapper._orig_attn
            orig.q_proj = attn_wrapper.q_proj.linear
            orig.k_proj = attn_wrapper.k_proj.linear
            orig.v_proj = attn_wrapper.v_proj.linear
            orig.o_proj = attn_wrapper.o_proj.linear
            layer.self_attn = orig

        # --- MLP: reconstruct the original HF MLP class with reparameterised projs ---
        mlp_wrapper = layer.mlp
        if isinstance(mlp_wrapper, FlatQuantLlamaMLP):
            new_mlp = object.__new__(mlp_wrapper._orig_mlp_cls)
            nn.Module.__init__(new_mlp)
            for name, value in mlp_wrapper._orig_mlp_attrs.items():
                setattr(new_mlp, name, value)
            new_mlp.gate_proj = mlp_wrapper.gate_proj.linear
            new_mlp.up_proj = mlp_wrapper.up_proj.linear
            new_mlp.down_proj = mlp_wrapper.down_proj.linear
            new_mlp.act_fn = mlp_wrapper.act_fn
            layer.mlp = new_mlp

    return model


# =========================================================================
# Part 5b — Layer-by-layer MSE Calibration  (core training loop)
# =========================================================================


def _project_flatquant_parameters(module: nn.Module) -> None:
    """Bound transform scales after an optimizer step."""
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "diag_left" in name or "diag_right" in name:
                parameter.data.clamp_(min=0.1, max=10.0)
            elif "diag_scale" in name:
                parameter.data.clamp_(min=1e-4, max=10.0)
            elif "raw_alpha_adc" in name:
                parameter.data.clamp_(min=-2.25, max=100.0)


def _resolve_flatquant_amp_dtype(
    model: nn.Module,
    requested_dtype: torch.dtype | None = None,
) -> torch.dtype:
    """Choose calibration autocast dtype without narrowing BF16 models to FP16."""
    supported_dtypes = {torch.float16, torch.bfloat16, torch.float32}
    if requested_dtype is not None:
        if requested_dtype not in supported_dtypes:
            raise ValueError(
                f"Unsupported FlatQuant calibration dtype: {requested_dtype}"
            )
        return requested_dtype

    for parameter in model.parameters():
        if parameter.is_floating_point() and parameter.dtype in supported_dtypes:
            return parameter.dtype
    return torch.float32


def _capture_calibration_batch(
    storage: torch.Tensor,
    batch: torch.Tensor,
    start: int,
    limit: int,
) -> int:
    """Copy every available batch element into calibration storage."""
    count = min(batch.shape[0], limit - start)
    if count <= 0:
        return start
    storage[start:start + count].copy_(batch[:count])
    return start + count


def _backward_in_microbatches(
    layer: nn.Module,
    terms: list[tuple[float, torch.Tensor]],
    references: torch.Tensor,
    start: int,
    batch_size: int,
    microbatch_size: int,
    kwargs_for: Callable[[int], dict],
    loss_func: nn.Module,
    autocast: Callable,
    parameters: list[nn.Parameter],
) -> torch.Tensor | None:
    """Gradient of ``loss / loss.detach()`` for one batch, in microbatches.

    The batch loss is ``sum_t weight_t * loss_func(reference, layer(inputs_t))``
    over ``terms`` (weight, inputs), each with mean reduction over the batch
    ``[start, start + batch_size)``. With equal sequence lengths that mean is
    the size-weighted mean of the microbatch losses, so every (microbatch,
    term) is forwarded and backpropagated on its own and only one graph is
    alive at a time. Each backward is seeded with 1 / (first non-zero
    contribution) to keep the gradient scale of the single-pass path under
    autocast, and the accumulated gradient is rescaled to 1 / (batch loss)
    at the end. The result is the gradient of the normalized batch loss the
    single-pass path computes, up to floating-point rounding.

    ``parameters`` must have no gradient when this is called. Returns the
    batch loss (float32, detached), or None when a contribution is not
    finite or the batch loss is zero; the caller then drops the gradients.
    """
    total: torch.Tensor | None = None
    scale: torch.Tensor | None = None
    for offset in range(0, batch_size, microbatch_size):
        size = min(microbatch_size, batch_size - offset)
        low = start + offset
        reference = references[low:low + size]
        kwargs = kwargs_for(size)
        for weight, inputs in terms:
            with autocast():
                output = layer(inputs[low:low + size], **kwargs)
                hidden = output[0] if isinstance(output, tuple) else output
                term_loss = loss_func(reference, hidden)
            contribution = term_loss.float() * (weight * size / batch_size)
            value = contribution.detach()
            if not torch.isfinite(value):
                return None
            if value == 0:
                # A zero mean-reduced loss has a zero gradient.
                del output, hidden, term_loss, contribution
                continue
            if scale is None:
                scale = value.clone()
            (contribution / scale).backward()
            total = value.clone() if total is None else total + value
            del output, hidden, term_loss, contribution
    if total is None or scale is None or not torch.isfinite(total) or total <= 0:
        return None
    factor = scale / total
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(factor.to(parameter.grad.dtype))
    return total


def calibrate_flat_quant(
    model: nn.Module,
    dataloader,
    device: torch.device,
    nsamples: int = 128,
    cali_bsz: int = 4,
    epochs: int = 15,
    flat_lr: float = 5e-3,
    diag_alpha: float = 0.5,
    add_diag: bool = True,
    lwc: bool = True,
    lac: bool = True,
    lambda_clip: float = 0.0,
    lambda_dead: float = 0.0,
    clip_margin: float = 1.0,
    dead_threshold: float = 1.0,
    penalty_projections: list[str] | None = None,
    lambda_band: float = 0.0,
    band_tau_lo: float = 1.0,
    band_tau_hi: float = 64.0,
    band_beta: float = 5.0,
    band_topk_frac: float = 0.2,
    freeze_clip: bool = False,
    kronecker_init: str = "random",
    loss_type: str = "mse",
    huber_delta: float = 1.0,
    lambda_center: float = 0.0,
    propagate_quant_inputs: bool = False,
    propagate_quant_alpha: float = 1.0,
    prop_alpha_early: float | None = None,
    prop_late_start: int = 8,
    diag_attn: bool = True,
    diag_mlp: bool = True,
    diag_mlp_up: bool = True,
    diag_mlp_down: bool = True,
    stochastic_prop: bool = False,
    stochastic_mode: str = "bernoulli",  # "bernoulli" | "beta"
    beta_param: float = 2.0,
    adc_noise_std: float = 0.0,
    amp_dtype: torch.dtype | None = None,
    calibration_layer_indices: set[int] | None = None,
    progress_checkpoint_path: str | None = None,
    progress_stage: str = "stage_a",
    resume_after_layer: int = -1,
    microbatch_size: int | None = None,
) -> nn.Module:
    """Train FlatQuant transforms layer-by-layer using MSE loss.

    Follows the official ``cali_flat_quant`` procedure:

    1. Run calibration data through the embedding layer to capture
       first-layer inputs (hidden states + all kwargs like masks and
       position embeddings).
    2. For each decoder layer (sequentially):

       a. Compute FP reference outputs  (``_ori_mode = True``)
       b. Initialise diagonal scales from activation / weight statistics
       c. Minimise  ``MSE(FP_output, quantised_output)``  over *epochs*
       d. Feed this layer's trained output as the next layer's input

    Parameters
    ----------
    model       : compatible gated-decoder model with FlatQuant wrappers applied.
    dataloader  : calibration data — iterable of (input_ids, …) tuples.
    device      : GPU device.
    nsamples    : number of calibration samples.
    cali_bsz    : mini-batch size for transform training.
    epochs      : training epochs per layer.
    flat_lr     : base learning rate for transform parameters.
    diag_alpha  : SmoothQuant-style α for diagonal initialisation.
    add_diag, lwc, lac : whether the respective features are enabled.
    calibration_layer_indices : train only these decoder layers and forward
                  the FP reference through the others. Without propagated
                  inputs a layer's training depends on FP activations only,
                  so disjoint subsets can be trained by separate processes
                  and combined with ``merge_flat_transform_parts``.
    microbatch_size : forward and backpropagate each batch of ``cali_bsz``
                  sequences in chunks of this size and take one optimizer
                  step on the accumulated gradient. The gradient equals the
                  single-pass one (see ``_backward_in_microbatches``), so
                  the steps, the schedule and the result match ``cali_bsz``
                  while peak memory follows the chunk. None or ``cali_bsz``
                  keeps the single-pass path.
    """
    if microbatch_size is not None and not 1 <= microbatch_size <= cali_bsz:
        raise ValueError(
            f"FlatQuant microbatch size must be in [1, cali_bsz={cali_bsz}], "
            f"got {microbatch_size}"
        )
    use_microbatches = microbatch_size is not None and microbatch_size < cali_bsz
    if use_microbatches and (
        lambda_clip > 0.0 or lambda_dead > 0.0 or lambda_band > 0.0 or lambda_center > 0.0
    ):
        raise ValueError(
            "FlatQuant microbatches do not support the ADC penalty terms "
            "(lambda_clip, lambda_dead, lambda_band, lambda_center)"
        )
    if use_microbatches:
        logger.info(
            "FlatQuant calibration: batches of %d in microbatches of %d, one "
            "optimizer step per batch on the accumulated gradient",
            cali_bsz,
            microbatch_size,
        )

    model.eval()
    use_cache = model.config.use_cache
    model.config.use_cache = False

    for param in model.parameters():
        param.requires_grad = False

    # ── AMP setup ──
    # Respect the model/requested compute dtype. Hard-coding FP16 here can
    # overflow late-layer MLP transforms in BF16 models even though BF16 has
    # sufficient exponent range.
    dtype = _resolve_flatquant_amp_dtype(model, amp_dtype)
    if torch.cuda.is_available() and dtype in (torch.float16, torch.bfloat16):
        traincast = functools.partial(
            torch.amp.autocast,
            device_type="cuda",
            dtype=dtype,
        )
    else:
        traincast = nullcontext
    logger.info("FlatQuant calibration compute dtype: %s", dtype)

    backbone = get_decoder_backbone(model)
    layers = get_decoder_layers(model)
    hidden_size = model.config.hidden_size

    # Move embedding + first layer to device for input capture
    layers[0] = layers[0].to(device)
    backbone.embed_tokens = backbone.embed_tokens.to(device)
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = backbone.rotary_emb.to(device)

    # ── Step 1: capture first-layer inputs ─────────────────────────
    #
    # We intercept the first decoder layer's forward to collect:
    #   • hidden-state inputs  (stored in `inps`)
    #   • all kwargs the decoder layer receives (attention_mask,
    #     position_embeddings, position_ids, etc.) so we can replay
    #     them during calibration.
    #
    # The inps tensor is allocated lazily on the first capture so its
    # sequence-length dimension matches the actual calibration data
    # (avoids the max_position_embeddings=131072 mismatch that would
    # break RoPE).

    inps = None  # shape will be (nsamples, actual_seqlen, hidden_size)
    cache = {"i": 0, "layer_kwargs": None}

    class _Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def __getattr__(self, name):
            """Expose decoder metadata inspected before the layer forward."""
            try:
                return super().__getattr__(name)
            except AttributeError:
                module = super().__getattr__("module")
                return getattr(module, name)

        def forward(self, inp, **kwargs):
            nonlocal inps
            if cache["i"] < nsamples:
                if inps is None:
                    inps = torch.zeros(
                        (nsamples, inp.shape[1], hidden_size),
                        dtype=dtype, device=device,
                    )
                cache["i"] = _capture_calibration_batch(
                    inps,
                    inp,
                    cache["i"],
                    nsamples,
                )
                if cache["layer_kwargs"] is None:
                    cache["layer_kwargs"] = kwargs
            raise ValueError("catch")

    layers[0] = _Catcher(layers[0])
    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= nsamples:
                break
            try:
                ids = batch[0] if isinstance(batch, (list, tuple)) else batch["input_ids"]
                model(ids.to(device))
            except ValueError:
                pass

    actual_nsamples = cache["i"]
    logger.info(f"Captured {actual_nsamples} calibration samples")
    inps = inps[:actual_nsamples]

    # Build kwargs for single-sample and batched layer calls.
    # The Catcher may have captured kwargs from a multi-sample batch
    # (depending on dataloader batch_size), so we normalise everything
    # to batch=1 first.  position_embeddings / position_ids broadcast
    # naturally from batch=1; only attention_mask needs explicit
    # expansion for the batched training calls.
    layer_kwargs = cache["layer_kwargs"] or {}

    for key in list(layer_kwargs.keys()):
        val = layer_kwargs[key]
        if isinstance(val, torch.Tensor) and val.dim() >= 1 and val.shape[0] > 1:
            layer_kwargs[key] = val[:1]
        elif isinstance(val, tuple):
            layer_kwargs[key] = tuple(
                v[:1] if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] > 1 else v
                for v in val
            )

    batch_kwargs = dict(layer_kwargs)
    attention_mask = layer_kwargs.get("attention_mask")
    if attention_mask is not None:
        batch_kwargs["attention_mask"] = attention_mask.expand(cali_bsz, -1, -1, -1)
    sized_kwargs = {cali_bsz: batch_kwargs}

    def _kwargs_for(size: int) -> dict:
        """Layer kwargs for a call on ``size`` sequences (microbatches)."""
        if size not in sized_kwargs:
            kwargs = dict(layer_kwargs)
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask.expand(size, -1, -1, -1)
            sized_kwargs[size] = kwargs
        return sized_kwargs[size]

    # Free GPU memory from embedding / rotary
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    backbone.embed_tokens = backbone.embed_tokens.cpu()
    if hasattr(backbone, "rotary_emb"):
        backbone.rotary_emb = backbone.rotary_emb.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── Step 2: layer-by-layer calibration ─────────────────────────
    fp_inps = inps.float()
    fp_outs = torch.zeros_like(fp_inps)
    # Propagated calibration: quant_inps tracks ADC-quantized hidden states.
    # Layer i is trained to map quant_inps (corrupted by previous ADC layers)
    # to fp_outs (FP reference), making each layer robust to upstream noise.
    # When disabled, quant_inps is the same tensor as fp_inps (no overhead).
    quant_inps: torch.Tensor = fp_inps.clone() if propagate_quant_inputs else fp_inps
    if loss_type == "l1":
        loss_func = nn.L1Loss()
    elif loss_type == "huber":
        loss_func = nn.HuberLoss(delta=huber_delta)
    else:
        loss_func = nn.MSELoss()

    num_layers = len(layers)
    selected_layers = (
        set(calibration_layer_indices)
        if calibration_layer_indices is not None
        else None
    )
    if selected_layers is not None:
        invalid_layers = sorted(
            index for index in selected_layers
            if index < 0 or index >= num_layers
        )
        if invalid_layers:
            raise ValueError(
                f"FlatQuant calibration layer indices out of range: "
                f"{invalid_layers}; model has {num_layers} layers"
            )
        logger.info(
            "FlatQuant targeted calibration layers: %s",
            sorted(selected_layers),
        )
    if resume_after_layer < -1 or resume_after_layer >= num_layers:
        raise ValueError(
            f"FlatQuant resume layer {resume_after_layer} is out of range for "
            f"a {num_layers}-layer model"
        )
    if resume_after_layer >= 0:
        logger.info(
            "FlatQuant resuming after completed layer %d",
            resume_after_layer,
        )
    if progress_checkpoint_path and not progress_stage:
        raise ValueError("FlatQuant progress stage must be non-empty")
    layer_bar = tqdm(range(num_layers), desc="FlatQuant layers", unit="layer")
    for i in layer_bar:
        layer_bar.set_postfix(layer=i)
        logger.info(f"========= FlatQuant calibration: Layer {i}/{num_layers - 1} =========")
        layer = layers[i].to(device)

        # Remember original dtypes so we can restore after float32 training
        dtype_dict = {}
        for name, param in layer.named_parameters():
            dtype_dict[name] = param.dtype
        with torch.no_grad():
            layer.float()

        # (a) Compute FP reference outputs ──────────────────────────
        layer.self_attn._ori_mode = True
        layer.mlp._ori_mode = True
        with torch.no_grad():
            for j in range(actual_nsamples):
                out = layer(fp_inps[j].unsqueeze(0), **layer_kwargs)
                if isinstance(out, tuple):
                    out = out[0]
                fp_outs[j] = out.squeeze(0)
        layer.self_attn._ori_mode = False
        layer.mlp._ori_mode = False

        # Sanity-check: warn if FP reference data contains NaN/Inf
        _inp_bad = torch.isnan(fp_inps[:actual_nsamples]).any() or torch.isinf(fp_inps[:actual_nsamples]).any()
        _out_bad = torch.isnan(fp_outs[:actual_nsamples]).any() or torch.isinf(fp_outs[:actual_nsamples]).any()
        if _inp_bad:
            logger.warning(f"Layer {i}: fp_inps contains NaN/Inf — skipping calibration")
            fp_inps, fp_outs = fp_outs, fp_inps
            continue
        if _out_bad:
            logger.warning(f"Layer {i}: fp_outs (FP reference) contains NaN/Inf — training may be unstable")

        resume_skip = i <= resume_after_layer
        targeted_skip = selected_layers is not None and i not in selected_layers
        if resume_skip or targeted_skip:
            skip_reason = (
                "already present in progress checkpoint"
                if resume_skip
                else "excluded from targeted test"
            )
            logger.info(
                "  layer %d: skipping optimization (%s); forwarding FP reference",
                i,
                skip_reason,
            )
            if resume_skip and propagate_quant_inputs:
                with torch.no_grad():
                    for batch_index in range(actual_nsamples // cali_bsz):
                        start = batch_index * cali_bsz
                        quant_output = layer(
                            quant_inps[start:start + cali_bsz],
                            **batch_kwargs,
                        )
                        if isinstance(quant_output, tuple):
                            quant_output = quant_output[0]
                        quant_inps[start:start + cali_bsz] = (
                            quant_output.detach().float()
                        )
            fp_inps, fp_outs = fp_outs, fp_inps
            for name, param in layer.named_parameters():
                param.requires_grad = False
                if name in dtype_dict:
                    param.data = param.to(dtype_dict[name])
            layers[i] = layer.cpu()
            del layer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        # (b) Initialise diagonal scales from activation / weight stats
        if add_diag:
            if diag_attn:
                layer.self_attn.init_diag_scale(alpha=diag_alpha)
            if diag_mlp:
                layer.mlp.init_diag_scale(alpha=diag_alpha)

        # (b2) Optionally re-initialize Kronecker factors to Hadamard rotation
        if kronecker_init == "hadamard":
            for _name, _m in layer.named_modules():
                if isinstance(_m, KroneckerTransform):
                    _init_kronecker_hadamard(_m)

        # (b3) raw_alpha_adc is initialised to 100.0 in __init__ (per-token-like).
        # Post-training calibration (step d5) will set it to p50 of actual
        # per-tile transformed activations captured during a no-grad forward pass.

        layer = layer.to(device)

        # (c) Set up trainable parameters & optimiser ───────────────
        for param in layer.parameters():
            param.requires_grad = False

        trained_params = [
            {
                "params": _get_params_by_pattern(
                    layer, ["trans.u_", "trans.v_", "trans.diag_left", "trans.diag_right"],
                ),
                "lr": flat_lr,
            },
        ]
        if add_diag:
            _diag_params = []
            for _n, _p in layer.named_parameters():
                if "diag_scale" not in _n:
                    continue
                _is_attn   = "self_attn" in _n
                _is_mlp_up = "up_gate_trans" in _n
                _is_mlp_dn = "down_trans" in _n
                _should_train = (
                    (_is_attn   and diag_attn) or
                    (_is_mlp_up and diag_mlp and diag_mlp_up) or
                    (_is_mlp_dn and diag_mlp and diag_mlp_down)
                )
                if _should_train:
                    _p.requires_grad_(True)
                    _diag_params.append(_p)
                else:
                    _p.requires_grad_(False)
            if _diag_params:
                trained_params.append({"params": _diag_params, "lr": flat_lr})
        if lwc and not freeze_clip:
            trained_params.append({
                "params": _get_params_by_pattern(layer, ["clip_factor_w"]),
                "lr": flat_lr * 10,
            })
        if lac and not freeze_clip:
            trained_params.append({
                "params": _get_params_by_pattern(layer, ["clip_factor_a"]),
                "lr": flat_lr * 10,
            })
        # raw_alpha_adc is NOT included in the optimizer.
        # Jointly learning alpha with transforms under PACT loss distorts the
        # Kronecker transforms (bypass PPL degrades from ~21 to ~700+).
        # Instead: transforms are trained with alpha=100 (per-token-like),
        # then alpha is calibrated post-training from actual xi statistics.

        # Inject penalty attrs — separate from adc_config, not mutating shared dict
        _penalty_projs = penalty_projections or ["o_proj", "down_proj"]
        for _name, _m in layer.named_modules():
            if isinstance(_m, FlatQuantLinear) and _m._adc_config is not None:
                _is_target = any(p in _name for p in _penalty_projs)
                _m._penalty_enabled        = _is_target and (lambda_clip > 0.0 or lambda_dead > 0.0)
                _m._penalty_lambda_clip    = lambda_clip
                _m._penalty_lambda_dead    = lambda_dead
                _m._penalty_clip_margin    = clip_margin
                _m._penalty_dead_threshold = dead_threshold
                _m._band_enabled           = _is_target and (lambda_band > 0.0)
                _m._band_lambda            = lambda_band
                _m._band_tau_lo            = band_tau_lo
                _m._band_tau_hi            = band_tau_hi
                _m._band_beta              = band_beta
                _m._band_topk_frac         = band_topk_frac
                _m._penalty_lambda_center  = lambda_center if _is_target else 0.0
                _m._adc_noise_std          = adc_noise_std

        optimizer = torch.optim.AdamW(trained_params)
        total_steps = epochs * (actual_nsamples // cali_bsz)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(total_steps, 1), eta_min=flat_lr * 1e-3,
        )

        # (d) Train transforms via MSE loss ─────────────────────────
        # Layer-wise alpha: early layers (i < prop_late_start) can use a
        # smaller propagation weight to preserve FP signal in the first blocks.
        _layer_alpha = propagate_quant_alpha
        if prop_alpha_early is not None and i < prop_late_start:
            _layer_alpha = prop_alpha_early

        n_batches = actual_nsamples // cali_bsz
        validation_batches = min(4, n_batches)

        def _validation_objective() -> float:
            """Evaluate fixed clean/propagated batches without updating parameters."""
            total = 0.0
            with torch.no_grad():
                for validation_index in range(validation_batches):
                    start = validation_index * cali_bsz
                    reference = fp_outs[start:start + cali_bsz]
                    with traincast():
                        if propagate_quant_inputs and 0.0 < _layer_alpha < 1.0:
                            clean_output = layer(
                                fp_inps[start:start + cali_bsz],
                                **batch_kwargs,
                            )
                            clean_hidden = (
                                clean_output[0]
                                if isinstance(clean_output, tuple)
                                else clean_output
                            )
                            quant_output = layer(
                                quant_inps[start:start + cali_bsz],
                                **batch_kwargs,
                            )
                            quant_hidden = (
                                quant_output[0]
                                if isinstance(quant_output, tuple)
                                else quant_output
                            )
                            objective = (
                                (1.0 - _layer_alpha)
                                * loss_func(reference, clean_hidden)
                                + _layer_alpha
                                * loss_func(reference, quant_hidden)
                            )
                        else:
                            validation_inputs = (
                                quant_inps[start:start + cali_bsz]
                                if propagate_quant_inputs and _layer_alpha > 0.0
                                else fp_inps[start:start + cali_bsz]
                            )
                            output = layer(validation_inputs, **batch_kwargs)
                            hidden = output[0] if isinstance(output, tuple) else output
                            objective = loss_func(reference, hidden)
                    total += objective.float().item()
            return total / max(validation_batches, 1)

        trainable_parameters = {
            name: parameter
            for name, parameter in layer.named_parameters()
            if parameter.requires_grad
        }
        best_validation = _validation_objective()
        best_parameters = {
            name: parameter.detach().clone()
            for name, parameter in trainable_parameters.items()
        }
        best_epoch = -1
        logger.info(
            "  layer %d initial validation objective=%.4e",
            i,
            best_validation,
        )
        if not math.isfinite(best_validation):
            raise RuntimeError(
                f"FlatQuant layer {i} has a non-finite initial validation "
                "objective; refusing to start calibration"
            )

        # Attach forward hooks to catch the first NaN-producing tensor.
        _nan_found: list[str] = []
        _nan_reported_tags: set[str] = set()

        def _make_nan_hook(tag: str) -> callable:
            def _hook(module, inp, out):
                if _nan_found:          # already reported once, stop checking
                    return
                t = out[0] if isinstance(out, (tuple, list)) else out
                if isinstance(t, torch.Tensor) and (torch.isnan(t).any() or torch.isinf(t).any()):
                    _nan_found.append(tag)
                    if tag not in _nan_reported_tags:
                        _nan_reported_tags.add(tag)
                        logger.warning(
                            f"Layer {i}: first NaN/Inf tensor → {tag}  "
                            f"shape={list(t.shape)}"
                        )
            return _hook

        _hooks = []
        for name, mod in layer.named_modules():
            _hooks.append(mod.register_forward_hook(_make_nan_hook(name)))

        # Time per optimizer step and peak GPU memory of this layer's training.
        _on_cuda = torch.cuda.is_available() and torch.device(device).type == "cuda"
        if _on_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        _train_started = time.perf_counter()
        _train_steps = 0

        epoch_bar = tqdm(range(epochs), desc=f"  L{i} epochs", unit="ep", leave=False)
        layer_aborted = False
        invalid_batch_limit = min(4, n_batches)
        for epoch in epoch_bar:
            epoch_mse = 0.0
            epoch_dead = 0.0
            epoch_clip = 0.0
            epoch_center = 0.0
            epoch_band = 0.0
            epoch_pen_count = 0
            nan_count = 0
            consecutive_invalid_batches = 0
            processed_batches = 0
            batch_bar = tqdm(range(n_batches), desc=f"    L{i} E{epoch} batches", unit="batch", leave=False)
            for j in batch_bar:
                processed_batches = j + 1
                idx = j * cali_bsz
                _nan_found.clear()
                # Per-batch alpha: deterministic or stochastic.
                # Bernoulli: each batch randomly uses either fp_inp or quant_inp
                #   (single forward, half the batches each). QDrop-style.
                # Beta: sample α ~ Beta(β,β) each batch, dual forward.
                #   β=1 → uniform[0,1]; β=2 → concentrated near 0.5.
                if propagate_quant_inputs and stochastic_prop:
                    if stochastic_mode == "bernoulli":
                        _batch_alpha = float(torch.bernoulli(torch.tensor(0.5)).item())
                    else:  # beta
                        _batch_alpha = float(
                            torch.distributions.Beta(beta_param, beta_param).sample().item()
                        )
                else:
                    _batch_alpha = _layer_alpha
                if use_microbatches:
                    # One (microbatch, input) graph at a time; the accumulated
                    # gradient is that of the normalized batch loss below.
                    if propagate_quant_inputs and 0.0 < _batch_alpha < 1.0:
                        _terms = [
                            (1.0 - _batch_alpha, fp_inps),
                            (_batch_alpha, quant_inps),
                        ]
                    elif propagate_quant_inputs and _batch_alpha > 0.0:
                        _terms = [(1.0, quant_inps)]
                    else:
                        _terms = [(1.0, fp_inps)]
                    optimizer.zero_grad()
                    loss = _backward_in_microbatches(
                        layer,
                        _terms,
                        fp_outs,
                        idx,
                        cali_bsz,
                        microbatch_size,
                        _kwargs_for,
                        loss_func,
                        traincast,
                        [p for g in optimizer.param_groups for p in g["params"]],
                    )
                else:
                    # Forward only under autocast — backward must run in float32
                    # to avoid float16 overflow (1/loss can exceed float16 max).
                    with traincast():
                        _fp_ref = fp_outs[idx:idx + cali_bsz]
                        if propagate_quant_inputs and 0.0 < _batch_alpha < 1.0:
                            # Dual forward: mix FP-input loss and quantized-input loss.
                            # (1-alpha)*MSE(layer(fp_inp), fp_ref) + alpha*MSE(layer(quant_inp), fp_ref)
                            _out_fp = layer(fp_inps[idx:idx + cali_bsz], **batch_kwargs)
                            _fp_hidden = _out_fp[0] if isinstance(_out_fp, tuple) else _out_fp
                            _out_q = layer(quant_inps[idx:idx + cali_bsz], **batch_kwargs)
                            quant_out = _out_q[0] if isinstance(_out_q, tuple) else _out_q
                            loss = ((1.0 - _batch_alpha) * loss_func(_fp_ref, _fp_hidden)
                                    + _batch_alpha * loss_func(_fp_ref, quant_out))
                        else:
                            # alpha=0 → fp path; alpha=1 or no prop → quant/fp path
                            if propagate_quant_inputs and _batch_alpha > 0.0:
                                _train_inp = quant_inps[idx:idx + cali_bsz]
                            else:
                                _train_inp = fp_inps[idx:idx + cali_bsz]
                            out = layer(_train_inp, **batch_kwargs)
                            quant_out = out[0] if isinstance(out, tuple) else out
                            loss = loss_func(_fp_ref, quant_out)
                        if lambda_clip > 0.0 or lambda_dead > 0.0 or lambda_band > 0.0 or lambda_center > 0.0:
                            _clip_acc = loss.new_zeros(())
                            _dead_acc = loss.new_zeros(())
                            _center_acc = loss.new_zeros(())
                            _band_acc = loss.new_zeros(())
                            _n_pen = 0
                            _n_center = 0
                            for _, _m in layer.named_modules():
                                if isinstance(_m, FlatQuantLinear):
                                    if (_m._penalty_enabled
                                            and _m._last_clip_penalty is not None):
                                        _clip_acc = _clip_acc + _m._last_clip_penalty.to(loss.device)
                                        _dead_acc = _dead_acc + _m._last_dead_penalty.to(loss.device)
                                        _n_pen += 1
                                    if (_m._penalty_lambda_center > 0
                                            and _m._last_center_penalty is not None):
                                        _center_acc = _center_acc + _m._last_center_penalty.to(loss.device)
                                        _n_center += 1
                                    if (_m._band_enabled
                                            and _m._last_band_penalty is not None):
                                        _band_acc = _band_acc + _m._last_band_penalty.to(loss.device)
                            if _n_pen > 0:
                                loss = loss + lambda_clip * _clip_acc / _n_pen \
                                           + lambda_dead * _dead_acc / _n_pen
                                epoch_clip += (_clip_acc / _n_pen).item()
                                epoch_dead += (_dead_acc / _n_pen).item()
                                epoch_pen_count += 1
                            if _n_center > 0:
                                loss = loss + lambda_center * _center_acc / _n_center
                                epoch_center += (_center_acc / _n_center).item()
                            _n_band = sum(
                                1 for _, _m in layer.named_modules()
                                if isinstance(_m, FlatQuantLinear) and _m._band_enabled
                            )
                            if _n_band > 0:
                                loss = loss + lambda_band * _band_acc / _n_band
                                epoch_band += (_band_acc / _n_band).item()
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    if use_microbatches:
                        optimizer.zero_grad()
                    nan_count += 1
                    consecutive_invalid_batches += 1
                    batch_bar.set_postfix(loss="NaN", nan=nan_count)
                    scheduler.step()
                    if consecutive_invalid_batches >= invalid_batch_limit:
                        layer_aborted = True
                        logger.error(
                            "Layer %d epoch %d: %d consecutive invalid forward "
                            "batches; aborting the layer and restoring its best checkpoint",
                            i,
                            epoch,
                            consecutive_invalid_batches,
                        )
                        break
                    continue
                epoch_mse += loss.detach().item()
                if not use_microbatches:
                    # Cast to float32 before backward so 1/loss doesn't overflow
                    loss_f32 = loss.float()
                    normalized_loss = loss_f32 / loss_f32.clone().detach()
                    optimizer.zero_grad()
                    normalized_loss.backward()
                # Guard: skip step if any gradient is NaN/Inf.
                # clip_grad_norm_ with a NaN grad returns NaN norm,
                # which then poisons ALL gradients and all parameters.
                all_params = [p for g in optimizer.param_groups for p in g["params"]]
                has_nan_grad = any(
                    p.grad is not None
                    and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                    for p in all_params
                )
                if has_nan_grad:
                    # Log which parameter has NaN/Inf gradient
                    param_name_map = {id(lp): n for n, lp in layer.named_parameters()}
                    for g in optimizer.param_groups:
                        for p in g["params"]:
                            if p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any()):
                                pname = param_name_map.get(id(p), "<unknown>")
                                finite_mask = ~torch.isnan(p.grad) & ~torch.isinf(p.grad)
                                if finite_mask.any():
                                    gmin = p.grad[finite_mask].min().item()
                                    gmax = p.grad[finite_mask].max().item()
                                else:
                                    gmin = gmax = float("nan")
                                n_nan = torch.isnan(p.grad).sum().item()
                                n_inf = torch.isinf(p.grad).sum().item()
                                logger.warning(
                                    f"Layer {i} batch {j}: NaN/Inf grad in '{pname}'  "
                                    f"nan={n_nan} inf={n_inf}  finite_range=[{gmin:.3e}, {gmax:.3e}]"
                                )
                    nan_count += 1
                    consecutive_invalid_batches += 1
                    batch_bar.set_postfix(loss="NaN/grad", nan=nan_count)
                    optimizer.zero_grad()
                    scheduler.step()
                    if consecutive_invalid_batches >= invalid_batch_limit:
                        layer_aborted = True
                        logger.error(
                            "Layer %d epoch %d: %d consecutive invalid gradient "
                            "batches; aborting the layer and restoring its best checkpoint",
                            i,
                            epoch,
                            consecutive_invalid_batches,
                        )
                        break
                    continue
                consecutive_invalid_batches = 0
                # Clip gradients to prevent explosion through 1/diag paths
                torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
                optimizer.step()
                # Project diag parameters to stay in safe range.
                # diag_left/diag_right: [0.1, 10] bounds both forward and inverse
                # amplification. This matters in deep decoders where a few late-layer
                # transforms can otherwise dominate the accumulated W4A4 error.
                # diag_scale: absorbed into LayerNorm at reparameterize time,
                #   so large values create large inference activations → huge
                #   per-tile act_scale → typical activations round to 0.
                #   Clamp to [1e-4, 10] to keep inference activation scales sane.
                _project_flatquant_parameters(layer)
                scheduler.step()
                _pf: dict = dict(
                    loss=f"{loss.item():.3e}",
                    mse=f"{epoch_mse / (j + 1 - nan_count):.3e}" if (j + 1 - nan_count) > 0 else "N/A",
                    nan=nan_count,
                )
                if lambda_clip > 0.0 or lambda_dead > 0.0:
                    if _n_pen > 0:
                        _pf["clip"] = f"{(_clip_acc / _n_pen).item():.3e}"
                        _pf["dead"] = f"{(_dead_acc / _n_pen).item():.3e}"
                if lambda_center > 0.0 and _n_center > 0:
                    _pf["center"] = f"{(_center_acc / _n_center).item():.3e}"
                if lambda_band > 0.0 and _n_band > 0:
                    _pf["band"] = f"{(_band_acc / _n_band).item():.3e}"
                batch_bar.set_postfix(**_pf)
            _train_steps += processed_batches
            lr = optimizer.param_groups[0]["lr"]
            ok = processed_batches - nan_count
            _epf = dict(
                lr=f"{lr:.2e}",
                mse=f"{epoch_mse:.3e}",
                ok=f"{ok}/{processed_batches}",
            )
            _log_extra = ""
            if epoch_pen_count > 0:
                _mean_dead = epoch_dead / epoch_pen_count
                _mean_clip = epoch_clip / epoch_pen_count
                _epf["dead"] = f"{_mean_dead:.3e}"
                if lambda_clip > 0.0:
                    _epf["clip"] = f"{_mean_clip:.3e}"
                _log_extra = f", dead={_mean_dead:.4e}, clip={_mean_clip:.4e}"
            if lambda_center > 0.0 and n_batches > 0:
                _mean_center = epoch_center / n_batches
                _epf["center"] = f"{_mean_center:.3e}"
                _log_extra += f", center={_mean_center:.4e}"
            if lambda_band > 0.0 and n_batches > 0:
                _mean_band = epoch_band / n_batches
                _epf["band"] = f"{_mean_band:.3e}"
                _log_extra += f", band={_mean_band:.4e}"
            epoch_bar.set_postfix(**_epf)
            logger.info(
                f"  layer {i} epoch {epoch}, lr={lr:.8f}, "
                f"mse={epoch_mse:.4e}, ok_batches={ok}/{processed_batches}"
                f" (target={n_batches}){_log_extra}"
            )
            if layer_aborted:
                break
            validation_objective = _validation_objective()
            logger.info(
                "  layer %d epoch %d validation objective=%.4e",
                i,
                epoch,
                validation_objective,
            )
            if math.isfinite(validation_objective) and validation_objective < best_validation:
                best_validation = validation_objective
                best_epoch = epoch
                with torch.no_grad():
                    for name, parameter in trainable_parameters.items():
                        best_parameters[name].copy_(parameter)

        with torch.no_grad():
            for name, parameter in trainable_parameters.items():
                parameter.copy_(best_parameters[name])
        logger.info(
            "  layer %d restored best checkpoint: epoch=%s validation=%.4e",
            i,
            "initial" if best_epoch < 0 else best_epoch,
            best_validation,
        )
        _train_seconds = time.perf_counter() - _train_started
        _memory_note = ""
        if _on_cuda:
            _memory_note = (
                f", peak GPU memory "
                f"{torch.cuda.max_memory_allocated(device) / 2 ** 30:.1f} GiB allocated / "
                f"{torch.cuda.max_memory_reserved(device) / 2 ** 30:.1f} GiB reserved"
            )
        logger.info(
            "  layer %d: %d optimizer steps in %.1f min (%.2f s/step)%s",
            i,
            _train_steps,
            _train_seconds / 60.0,
            _train_seconds / max(_train_steps, 1),
            _memory_note,
        )
        # Log diag parameter ranges to catch blow-up early
        for name, param in layer.named_parameters():
            if "diag_scale" in name or "diag_left" in name or "diag_right" in name:
                with torch.no_grad():
                    p = param.data
                    logger.info(
                        f"  layer {i} [{name}] "
                        f"min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f}"
                    )
        for h in _hooks:
            h.remove()
        if layer_aborted:
            if best_epoch < 0:
                raise RuntimeError(
                    f"FlatQuant layer {i} became numerically invalid before "
                    "finding an improved checkpoint; refusing to continue"
                )
            logger.warning(
                "Layer %d recovered from invalid batches using epoch %d "
                "(validation %.4e)",
                i,
                best_epoch,
                best_validation,
            )

        # (d5) Post-training per-tile PACT alpha calibration.
        # Transforms are now converged.  Run a few no-grad batches through the
        # layer to capture actual per-tile TRANSFORMED activation xi values
        # (xi already has ln_trans / up_gate_trans applied, which is what PACT
        # clips at inference).  Set raw_alpha_adc to p50 per tile.
        _fql_with_alpha = [
            m for _, m in layer.named_modules()
            if isinstance(m, FlatQuantLinear) and m.raw_alpha_adc is not None
        ]
        if _fql_with_alpha:
            for _m in _fql_with_alpha:
                _m._alpha_calib_mode = True
                _m._alpha_calib_tiles = []
            with torch.no_grad():
                _n_calib_batches = min(4, actual_nsamples // cali_bsz)
                for j in range(_n_calib_batches):
                    idx = j * cali_bsz
                    layer(fp_inps[idx:idx + cali_bsz], **batch_kwargs)
            for _m in _fql_with_alpha:
                _m._alpha_calib_mode = False
                if _m._alpha_calib_tiles and all(_m._alpha_calib_tiles):
                    _new_raws: list[float] = []
                    for _t_batches in _m._alpha_calib_tiles:
                        if _t_batches:
                            _cat = torch.cat([s.flatten() for s in _t_batches])
                            _sidx = torch.randperm(_cat.numel())[
                                :min(200_000, _cat.numel())
                            ]
                            _p50 = torch.quantile(_cat.abs()[_sidx], 0.50).clamp(min=1e-3)
                            _r = torch.log(torch.expm1(_p50)).clamp(min=-5.0, max=5.0)
                            _new_raws.append(_r.item())
                        else:
                            _new_raws.append(0.541)   # fallback: alpha≈1
                    if len(_new_raws) == _m.raw_alpha_adc.shape[0]:
                        _m.raw_alpha_adc.data.copy_(
                            torch.tensor(_new_raws, device=_m.raw_alpha_adc.device)
                        )
                _m._alpha_calib_tiles = []
            logger.info(
                f"  layer {i}: post-training PACT alpha calibrated for "
                f"{len(_fql_with_alpha)} projections"
            )

        # Propagated calibration: update quant_inps with quantized outputs of this layer.
        # Next layer will receive ADC-corrupted inputs (as it would at inference).
        if propagate_quant_inputs:
            with torch.no_grad():
                for _j in range(actual_nsamples // cali_bsz):
                    _idx = _j * cali_bsz
                    _qo = layer(quant_inps[_idx:_idx + cali_bsz], **batch_kwargs)
                    if isinstance(_qo, tuple):
                        _qo = _qo[0]
                    quant_inps[_idx:_idx + cali_bsz] = _qo.detach().float()
            logger.info(f"  layer {i}: propagated quantized activations → next layer")

        # Feed this layer's output as the next layer's input
        fp_inps, fp_outs = fp_outs, fp_inps

        # Restore dtypes and move to CPU
        for name, param in layer.named_parameters():
            param.requires_grad = False
            if name in dtype_dict:
                param.data = param.to(dtype_dict[name])
        layers[i] = layer.cpu()
        del layer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if progress_checkpoint_path:
            save_flat_transforms(
                model,
                progress_checkpoint_path,
                metadata={
                    "stage": progress_stage,
                    "last_completed_layer": i,
                    "num_layers": num_layers,
                    "amp_dtype": str(dtype),
                    "propagate_quant_inputs": propagate_quant_inputs,
                    "calibration_layer_indices": (
                        sorted(selected_layers) if selected_layers is not None else None
                    ),
                },
            )
            logger.info(
                "FlatQuant progress checkpoint updated after layer %d: %s",
                i,
                progress_checkpoint_path,
            )

    del inps, fp_inps, fp_outs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model.config.use_cache = use_cache
    logger.info("FlatQuant calibration complete")
    return model


def _get_params_by_pattern(
    module: nn.Module, patterns: list[str],
) -> list[nn.Parameter]:
    """Collect parameters whose names contain any of *patterns*."""
    params = []
    for name, param in module.named_parameters():
        if any(p in name for p in patterns):
            param.requires_grad = True
            params.append(param)
    return params


# =========================================================================
# Part 6 — E3 Sanity-check helpers
# =========================================================================

def capture_layer_outputs(
    model: nn.Module,
    sample_input: dict,
    device: torch.device,
) -> dict:
    """Capture per-layer FlatQuant wrapper outputs for a fixed sample.

    Registers forward hooks on every ``FlatQuantLlamaMLP`` and
    ``FlatQuantLlamaAttention`` instance and runs a single no-grad forward
    pass.  Returns::

        {layer_idx: {'mlp': tensor_cpu, 'attn': tensor_cpu}}

    Works regardless of whether the model is in calibration mode or
    inference mode, so you can call it before *and* after
    ``reparameterize_model()`` + ADC conversion to compare the outputs.
    """
    outputs: dict = {}
    hooks: list = []

    for i, layer in enumerate(get_decoder_layers(model)):
        outputs[i] = {}

        if isinstance(layer.mlp, FlatQuantLlamaMLP):
            def _mlp_hook(__m, __inp, out, idx=i):  # noqa: ARG001
                outputs[idx]["mlp"] = out.detach().cpu()
            hooks.append(layer.mlp.register_forward_hook(_mlp_hook))

        if isinstance(layer.self_attn, FlatQuantLlamaAttention):
            def _attn_hook(__m, __inp, out, idx=i):  # noqa: ARG001
                # attention forward returns (hidden_state, past_kv, ...)
                tensor = out[0] if isinstance(out, (tuple, list)) else out
                outputs[idx]["attn"] = tensor.detach().cpu()
            hooks.append(layer.self_attn.register_forward_hook(_attn_hook))

    # Use the device the model's embedding table actually lives on —
    # after FlatQuant layer-by-layer calibration the model may still be on CPU
    # even if `device` is cuda.
    try:
        actual_device = next(model.parameters()).device
    except StopIteration:
        actual_device = device

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            input_ids = sample_input["input_ids"].to(actual_device)
            attn_mask = sample_input.get("attention_mask")
            kwargs = {}
            if attn_mask is not None:
                kwargs["attention_mask"] = attn_mask.to(actual_device)
            model(input_ids=input_ids, **kwargs)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    return outputs


def compare_layer_outputs(
    before: dict,
    after: dict,
    log: "logging.Logger | None" = None,
) -> dict:
    """Compare per-layer outputs from two :func:`capture_layer_outputs` calls.

    Args:
        before: Outputs captured in calibration/FlatQuant mode.
        after:  Outputs captured in inference/ADC mode.
        log:    Optional logger; if *None* the module-level logger is used.

    Returns:
        Nested dict ``{layer_idx: {part: {'mse': float, 'rel_error': float}}}``
        where *part* is ``'mlp'`` or ``'attn'``.
    """
    if log is None:
        log = logger

    results: dict = {}
    all_mse: list = []
    all_rel: list = []

    for i in sorted(before.keys()):
        results[i] = {}
        for part in ("mlp", "attn"):
            b_dict = before.get(i, {})
            a_dict = after.get(i, {})
            if part not in b_dict or part not in a_dict:
                continue
            b = b_dict[part].float()
            a = a_dict[part].float()
            mse = float((b - a).pow(2).mean())
            ref = float(b.pow(2).mean())
            rel = mse / (ref + 1e-10)
            results[i][part] = {"mse": mse, "rel_error": rel}
            all_mse.append(mse)
            all_rel.append(rel)
            log.debug(f"  Layer {i:3d} {part}: MSE={mse:.4e}  rel={rel:.3%}")

    if all_mse:
        log.info(
            "E3 Sanity Check — calibration vs inference mismatch:\n"
            f"  Mean MSE:       {sum(all_mse) / len(all_mse):.4e}\n"
            f"  Max  MSE:       {max(all_mse):.4e}\n"
            f"  Mean rel error: {sum(all_rel) / len(all_rel):.3%}\n"
            f"  Max  rel error: {max(all_rel):.3%}"
        )
    else:
        log.warning("E3: no layer outputs were captured — check model wrapping")

    return results


# =========================================================================
# Part 7 — Save / Load Transforms
# =========================================================================

def save_flat_transforms(
    model: nn.Module,
    path: str,
    metadata: dict | None = None,
) -> None:
    """Save FlatQuant transform state dicts for all layers.

    Saves Kronecker transforms AND LWC/LAC clip factors — both are required
    to reproduce the reparameterized weights on reload.
    """
    transforms = {}
    if metadata is not None:
        transforms["_metadata"] = dict(metadata)
    for i, layer in enumerate(get_decoder_layers(model)):
        state = {}
        if isinstance(layer.self_attn, FlatQuantLlamaAttention):
            state["attn_ln_trans"] = layer.self_attn.ln_trans.state_dict()
            # LWC/LAC clip factors and alpha_adc for attention projections
            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                fql = getattr(layer.self_attn, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    proj_state = {}
                    if fql.lwc and hasattr(fql, "clip_factor_w_max"):
                        proj_state["clip_factor_w_max"] = fql.clip_factor_w_max.data
                        proj_state["clip_factor_w_min"] = fql.clip_factor_w_min.data
                    if hasattr(fql, "a_quantizer") and fql.a_quantizer.lac:
                        proj_state["clip_factor_a"] = fql.a_quantizer.clip_factor.data
                    if fql.raw_alpha_adc is not None:
                        proj_state["raw_alpha_adc"] = fql.raw_alpha_adc.data.clone()
                    if proj_state:
                        state[f"attn_{proj_name}_clip"] = proj_state
        if isinstance(layer.mlp, FlatQuantLlamaMLP):
            state["mlp_up_gate_trans"] = layer.mlp.up_gate_trans.state_dict()
            state["mlp_down_trans"] = layer.mlp.down_trans.state_dict()
            # LWC/LAC clip factors and alpha_adc for MLP projections
            for proj_name in ("gate_proj", "up_proj", "down_proj"):
                fql = getattr(layer.mlp, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    proj_state = {}
                    if fql.lwc and hasattr(fql, "clip_factor_w_max"):
                        proj_state["clip_factor_w_max"] = fql.clip_factor_w_max.data
                        proj_state["clip_factor_w_min"] = fql.clip_factor_w_min.data
                    if hasattr(fql, "a_quantizer") and fql.a_quantizer.lac:
                        proj_state["clip_factor_a"] = fql.a_quantizer.clip_factor.data
                    if fql.raw_alpha_adc is not None:
                        proj_state["raw_alpha_adc"] = fql.raw_alpha_adc.data.clone()
                    if proj_state:
                        state[f"mlp_{proj_name}_clip"] = proj_state
        if state:
            transforms[i] = state
    absolute_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    temporary_path = f"{absolute_path}.tmp.{os.getpid()}"
    torch.save(transforms, temporary_path)
    os.replace(temporary_path, absolute_path)
    logger.info(f"Saved FlatQuant transforms to {path}")


def load_flat_transform_metadata(path: str) -> dict:
    """Read optional checkpoint metadata without exposing layer state."""
    transforms = torch.load(path, map_location="cpu")
    metadata = transforms.get("_metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid FlatQuant checkpoint metadata in {path}")
    return dict(metadata)


def load_flat_transforms(model: nn.Module, path: str) -> nn.Module:
    """Load pre-trained FlatQuant transforms into an already-wrapped model.

    Restores both Kronecker transforms and LWC/LAC clip factors so that
    fq_reparameterize_model() produces the same weights as during training.
    """
    try:
        _device = next(model.parameters()).device
    except StopIteration:
        _device = torch.device("cpu")

    transforms = torch.load(path, map_location=_device)
    for i, state in transforms.items():
        if not isinstance(i, int):
            continue
        layer = get_decoder_layers(model)[i]

        # --- Attention ---
        if "attn_ln_trans" in state and isinstance(layer.self_attn, FlatQuantLlamaAttention):
            layer.self_attn.ln_trans.load_state_dict(state["attn_ln_trans"])
            layer.self_attn.ln_trans.to(_device)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            clip_key = f"attn_{proj_name}_clip"
            if clip_key in state and isinstance(layer.self_attn, FlatQuantLlamaAttention):
                fql = getattr(layer.self_attn, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    ps = state[clip_key]
                    if "clip_factor_w_max" in ps and hasattr(fql, "clip_factor_w_max"):
                        fql.clip_factor_w_max.data.copy_(ps["clip_factor_w_max"].to(_device))
                        fql.clip_factor_w_min.data.copy_(ps["clip_factor_w_min"].to(_device))
                    if "clip_factor_a" in ps and fql.a_quantizer.lac:
                        fql.a_quantizer.clip_factor.data.copy_(ps["clip_factor_a"].to(_device))
                    if "raw_alpha_adc" in ps and fql.raw_alpha_adc is not None:
                        fql.raw_alpha_adc.data.copy_(ps["raw_alpha_adc"].to(_device))

        # --- MLP ---
        if "mlp_up_gate_trans" in state and isinstance(layer.mlp, FlatQuantLlamaMLP):
            layer.mlp.up_gate_trans.load_state_dict(state["mlp_up_gate_trans"])
            layer.mlp.up_gate_trans.to(_device)
        if "mlp_down_trans" in state and isinstance(layer.mlp, FlatQuantLlamaMLP):
            layer.mlp.down_trans.load_state_dict(state["mlp_down_trans"])
            layer.mlp.down_trans.to(_device)
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            clip_key = f"mlp_{proj_name}_clip"
            if clip_key in state and isinstance(layer.mlp, FlatQuantLlamaMLP):
                fql = getattr(layer.mlp, proj_name, None)
                if isinstance(fql, FlatQuantLinear):
                    ps = state[clip_key]
                    if "clip_factor_w_max" in ps and hasattr(fql, "clip_factor_w_max"):
                        fql.clip_factor_w_max.data.copy_(ps["clip_factor_w_max"].to(_device))
                        fql.clip_factor_w_min.data.copy_(ps["clip_factor_w_min"].to(_device))
                    if "clip_factor_a" in ps and fql.a_quantizer.lac:
                        fql.a_quantizer.clip_factor.data.copy_(ps["clip_factor_a"].to(_device))
                    if "raw_alpha_adc" in ps and fql.raw_alpha_adc is not None:
                        fql.raw_alpha_adc.data.copy_(ps["raw_alpha_adc"].to(_device))

    logger.info(f"Loaded FlatQuant transforms from {path}")
    return model


# Metadata stage of a transforms file that holds Stage A for a subset of the
# decoder layers (calibrate_flat_quant with calibration_layer_indices).
STAGE_A_PART_STAGE = "stage_a_part"


def merge_flat_transform_parts(part_paths: list[str], output_path: str) -> dict:
    """Combine Stage A parts trained on disjoint layer subsets into one file.

    Every part is a transforms file with metadata ``stage == "stage_a_part"``
    and ``layer_indices``, the decoder layers that part trained. The merged
    file takes each layer from the part that trained it and loads with
    ``load_flat_transforms``. The parts must agree on the model depth, the
    calibration dtype and, when present, the ``signature`` of the run, and
    together cover every layer exactly once. Returns the merged metadata.
    """
    if not part_paths:
        raise ValueError("No FlatQuant Stage A parts to merge")
    layers: dict[int, dict] = {}
    owners: dict[int, str] = {}
    shared = None
    parts = []
    for path in part_paths:
        part = torch.load(path, map_location="cpu")
        metadata = part.get("_metadata")
        if not isinstance(metadata, dict) or metadata.get("stage") != STAGE_A_PART_STAGE:
            raise ValueError(f"Not a FlatQuant Stage A part: {path}")
        indices = metadata.get("layer_indices")
        if (
            not isinstance(indices, list)
            or not indices
            or not all(isinstance(index, int) for index in indices)
        ):
            raise ValueError(f"FlatQuant Stage A part without layer indices: {path}")
        common = (
            metadata.get("num_layers"),
            metadata.get("amp_dtype"),
            metadata.get("signature"),
        )
        if shared is None:
            shared = common
        elif common != shared:
            raise ValueError(
                "FlatQuant Stage A parts come from different runs: "
                f"{path} has (num_layers, amp_dtype, signature)={common}, "
                f"expected {shared}"
            )
        for index in indices:
            if index in owners:
                raise ValueError(
                    f"Decoder layer {index} is in two FlatQuant Stage A parts: "
                    f"{owners[index]} and {path}"
                )
            if index not in part:
                raise ValueError(f"{path} holds no transforms for decoder layer {index}")
            owners[index] = path
            layers[index] = part[index]
        parts.append({"path": os.path.abspath(path), "layer_indices": sorted(indices)})

    num_layers, amp_dtype, signature = shared
    if not isinstance(num_layers, int) or num_layers <= 0:
        raise ValueError(f"FlatQuant Stage A parts have no valid num_layers: {num_layers}")
    missing = sorted(set(range(num_layers)) - set(owners))
    unexpected = sorted(set(owners) - set(range(num_layers)))
    if missing or unexpected:
        raise ValueError(
            f"FlatQuant Stage A parts do not cover the {num_layers} decoder layers "
            f"exactly once: missing {missing}, out of range {unexpected}"
        )

    metadata = {
        "stage": "stage_a_merged",
        "num_layers": num_layers,
        "amp_dtype": amp_dtype,
        "signature": signature,
        "parts": parts,
    }
    merged = {"_metadata": metadata}
    for index in sorted(layers):
        merged[index] = layers[index]
    absolute_path = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(absolute_path), exist_ok=True)
    temporary_path = f"{absolute_path}.tmp.{os.getpid()}"
    torch.save(merged, temporary_path)
    os.replace(temporary_path, absolute_path)
    logger.info(
        "Merged %d FlatQuant Stage A parts (%d layers) into %s",
        len(parts),
        num_layers,
        output_path,
    )
    return metadata


def propagate_alpha_adc_to_tiled(model: nn.Module) -> None:
    """Propagate learned alpha_adc from FlatQuantLinear to TiledLinearADC.

    After ``replace_linear_with_adc``, each ``FlatQuantLinear.linear`` is a
    ``TiledLinearADC``.  This function reads ``raw_alpha_adc`` from every
    ``FlatQuantLinear`` and calls ``TiledLinearADC.set_alpha_adc`` so that
    inference uses the same PACT clip threshold that was learned during
    FlatQuant calibration.

    Must be called **after** ``replace_linear_with_adc`` and **before**
    any quantized inference.
    """
    from ADC.llama.core.adc_layers import TiledLinearADC
    n_propagated = 0
    for _, module in model.named_modules():
        if not isinstance(module, FlatQuantLinear):
            continue
        if module.raw_alpha_adc is None:
            continue
        if not isinstance(module.linear, TiledLinearADC):
            continue
        with torch.no_grad():
            alphas = torch.nn.functional.softplus(module.raw_alpha_adc).clamp(min=1e-6)
        if alphas.numel() == 1:
            module.linear.set_alpha_adc(float(alphas.item()))
        else:
            module.linear.set_alpha_adc([float(a) for a in alphas])
        n_propagated += 1
    logger.info(f"Propagated alpha_adc to {n_propagated} TiledLinearADC layers")
