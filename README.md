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

```python
from mate import deep_gemm

# l1_weights 和 l2_weights 是 transform_weights_for_mega_moe 的结果。
# sym_buffer 内已填好 FP8 输入、scale、Top-K 索引和路由权重。
down_weight, down_scale = l2_weights
down_scale_64col = down_scale.repeat_interleave(2, dim=1).contiguous()

deep_gemm.fp8_fp8_mega_moe_single_kernel(
    y,
    l1_weights,
    (down_weight, down_scale_64col),
    sym_buffer,
    compute_m=32,
    preweight_routing=True,
    prefetch_next_tile=False,
)
```

`compute_m` 支持 32、64、256。EP8 每卡 128 token、每专家 32 行时，以上配置在本次测试中最快。启用 `preweight_routing` 会将路由权重折进 SwiGLU 后给 Down 使用的 FP8 scale，改变 BF16 舍入的位置。接口和缓冲区说明见 [MegaMoE API](docs/source/api/mega_moe.rst)。

## S5000 EP8 测试

GLM-5.3 路由专家形状，H=6144、I=2048、256 专家、Top‑8。每卡 128 token、命中 32 个本地专家、每专家 32 行。计时从 FP8 输入和路由就绪开始，覆盖 dispatch 到 combine 的 GPU 流程。每个样本取八卡最长 GPU 时间，三轮平衡顺序对照，每种路径 336 个样本。

| 路径 | P50 | P95 |
|---|---:|---:|
| 单 kernel，M64，开启跨 tile 预取 | 1.445 ms | 1.520 ms |
| 单 kernel，M32，开启跨 tile 预取 | 1.403 ms | 1.471 ms |
| 单 kernel，M32，关闭跨 tile 预取 | **1.392 ms** | **1.460 ms** |
| MATE 两阶段 decode | 1.180 ms | 1.245 ms |

三条单 kernel 路径均在 SwiGLU 后加权。与 M64 相比，最快的 M32 单 kernel 降低了约 53 µs（3.7%）的 P50。均匀路由、带掩码和有符号权重、专家负载倾斜、热点专家四组测试中，相对相同加权方式的 M64 单 kernel 的相对 L2 误差为 0。

```bash
MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  python benchmarks/bench_s5000_megamoe.py --samples 56 --rounds 3
```
