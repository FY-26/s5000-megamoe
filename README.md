# S5000 MegaMoE

基于 [MooreThreads MATE v0.2.8.post2](https://github.com/MooreThreads/mate/tree/v0.2.8.post2) 的 S5000（MP31）FP8 MoE 实验实现。单次 kernel launch 包含 MTLink P2P dispatch、GateUp、SwiGLU、FP8 重量化、Down、远端写回和 Top‑K combine。

## 构建

在装有 MUSA 5.2、支持 MUSA 的 PyTorch 和 MCCL 的 S5000 Linux 环境中运行。

```bash
git clone --recurse-submodules https://github.com/FY-26/s5000-megamoe.git
cd s5000-megamoe
export MUSA_HOME=/usr/local/musa-5.2
export PATH="$MUSA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MUSA_HOME/lib:$MUSA_HOME/lib64:${LD_LIBRARY_PATH:-}"
python -m pip install --no-build-isolation -e .
```

完整的依赖和构建选项见 [MATE 上游说明](README.upstream.md)。此仓库保留 MATE 的 Apache-2.0 许可证。

## 调用

先通过 `transform_weights_for_mega_moe` 准备 `l1_weights` 和 `l2_weights`。在加载权重时重排 FP8 数据，保持原张量形状供接口校验。

```python
import torch
from mate import deep_gemm

def pack_tiles(weight, *, k_major):
    experts, n, k = weight.shape
    tiles = weight.view(torch.uint8).view(experts, n // 256, 256, k // 128, 128)
    axes = (0, 3, 1, 2, 4) if k_major else (0, 1, 3, 2, 4)
    return tiles.permute(axes).contiguous().view_as(weight).view(weight.dtype)

def prepare_decode(l1_weights, l2_weights):
    return tuple((pack_tiles(w, k_major=True), s) for w, s in (l1_weights, l2_weights))

def prepare_prefill(l1_weights, l2_weights):
    gate, gate_scales = l1_weights
    down, down_scales = l2_weights
    return (
        (pack_tiles(gate, k_major=False), gate_scales),
        (pack_tiles(down, k_major=False), down_scales.repeat_interleave(2, dim=1)),
    )
```

在加载权重时调用 `prepare_decode` 或 `prepare_prefill`，保存返回的两组权重。每次执行前把 FP8 输入、量化 scale、Top‑K 索引和路由权重写入 `sym_buffer`。输出 `y` 为 BF16，每行对应一个源 token。

```python
# M32 decode，每卡 1–128 个 token
deep_gemm.fp8_fp8_mega_moe_single_decode(y, decode_l1, decode_l2, sym_buffer)

# M64 prefill，每卡 196 或 256 个 token 的实测配置
variant, stages = {
    196: ("m64_tme_packed_weights_three_stages", 3),
    256: ("m64_tme_packed_stream_weights", 2),
}[y.size(0)]
deep_gemm.fp8_fp8_mega_moe_single_kernel(
    y,
    prefill_l1,
    prefill_l2,
    sym_buffer,
    compute_m=64,
    compact_dispatch=True,
    compact_variant=variant,
    pipeline_stages=stages,
    preweight_routing=True,
)
```

M64 路径将路由权重折进 SwiGLU 后供 Down 使用的 FP8 scale，改变 BF16 舍入的位置。接口和缓冲区说明见 [MegaMoE API](docs/source/api/mega_moe.rst)。

## S5000 EP8 测试

在 8 张 S5000 上测试 GLM‑5.3 的 17 个 MoE 层。权重来自模型 checkpoint，H=6144、I=2048、256 专家、Top‑8。每层取八卡中最长的 GPU 时长后合计 17 层，计时覆盖 BF16 输入量化、跨卡派发、专家计算和合并。

| 每卡 Batch | 每专家有效行 | 单 kernel P50 / P95 | MATE P50 / P95 | P50 降幅 |
|---:|---:|---:|---:|---:|
| 128 | 32 | 17.600 / 17.709 ms | 17.664 / 17.787 ms | 0.36% |
| 196 | 49 | 19.936 / 20.166 ms | 27.814 / 28.056 ms | 28.3% |
| 256 | 64 | 19.865 / 20.229 ms | 28.768 / 29.351 ms | 30.9% |

Batch 128 对照 MATE 两阶段 decode，每个后端采样 20 次，细小差距随执行顺序变化。Batch 196 和 256 对照 MATE 三阶段 prefill，每个后端各采样 40 次。每档的两个后端分别通过 51 项独立 FP32 校验。
