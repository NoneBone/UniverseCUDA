# Ada 4060Ti 测试结果

## 版本介绍

v1 block只有1个warp进行 fragement(16 * 16) mma。具备最好的性能。精度全是half，没看到混合精度。
划分参数为： const int WMMA_M = 16, const int WMMA_N = 16, const int WMMA_K = 16,

v2 提高block的工作负载为 4*2 的 fragement(16 * 16)，也有 8 个warp。
采用8个warp： const int WMMA_TILE_M = 4, const int WMMA_TILE_N = 2

v3 提高warp的工作量为原本到的 8 倍。
进一步划分warp：constexpr int WARP_TILE_M = 2; constexpr int WARP_TILE_N = 4;

v4 基于 v3 的基础上引入 double buffer 与 CP_ASYNC，把 K 维度的访存流水化，使 8 个 warp 的计算始终饱和，真正发挥出 128×128 WMMA block 的吞吐上限。

## debug 模式

|      | time  | throughput |
| ---- | ----- | ---------- |
| v1   | 2     | 1.074      |
| v2   | 2.38  | 0.902      |
| v3   | 2.03  | 1.057      |
| v4   | 2.147 | 1.00       |

分析： debug模式啥也看不出来

```sh
thpt =  (M * N * K * 2)/1E-12/time=512×1024×2048×2/10^(−12)/time×1000 Tflops
```
## release 模式

|      | time  | throughput |
| ---- | ----- | ---------- |
| v1   | 0.249  | 8.636      |
| v2   | 0.129  | 16.591      |
| v3   | 0.081  | 26.446      |
| v4   | 0.045 | 48.193       |

性能提升相当显著，NCU分析性能问题，解释提升的指标
v1问题为：理论请求的 sector 数比实际需要多，没有BC问题。

v2较v1耗时更低，整体计算吞吐下降，整体memory访存吞吐略微上升，v2存在严重的访存未合并问题，严重的BC问题。
计算：TENSOR的pipe 使用率翻倍了。SM的busy程度翻倍。理论Occupancy翻倍
访存：DRAM 吞吐量翻倍。L1和L2变化不大。

v3较v2耗时更低。但理论 occupancy下降了！v2的访存未合并问题变为1/3。严重的BC问题3M
整体计算吞吐百分比上升，整体memory访存百分比下降。
屋顶图，L1和L2的计算强度提升，DRAM的计算强度不变，但带宽利用率提升。
计算：TENSOR的pipe 使用率提升, LSU单元利用率下降。
访存：

v4基于v3重叠存算。计算利用率飙升，访存利用率较v3略微下降。BC问题怎么都消除了？
memory出现了异步拷贝指令的情况。
计算：TENSOR的pipe 使用率超过50%，
访存：内存吞吐翻倍。

## benchMark 测试

```sh
Kernel               Warmup(ms)      Avg(ms)       TFLOPS        vs_v1       Max diff       Avg diff
---------------------------------------------------------------------------------------------------
cublas_tensor_op          1.777        1.873       73.393        7.760x       0.000000       0.000000
v1_naive                 14.994       14.532        9.457        1.000x       0.000000       0.000000
v2_mma4x2                 7.488        7.476       18.385        1.944x       0.000000       0.000000
v3_warp2x4                4.425        4.514       30.451        3.220x       0.000000       0.000000
v4_dbuf_async             2.549        2.595       52.962        5.600x       0.000000       0.000000

```

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target benchmark_wmma_versions -j
./build/4_tensor_core_wmma/benchmark_wmma_versions 4096 4096 4096 10 50 1
```

# NCU 分析

```sh
cd ./build
op=hgemm_v1
skip=1
launch=10
NCU_DIR=./WMMA/NCU
mkdir -p "${NCU_DIR}" || { echo "X Failed to create the directory"; exit 1; }
sudo /usr/local/cuda-12.8/bin/ncu \
  --set full --launch-skip "${skip}" \
  --launch-count "${launch}" \
  -k regex:"wmma" \
  --target-processes all \
  -f -o $NCU_DIR/"$op"_attn.ncu-rep \
  4_tensor_core_wmma/$op \
  >> $NCU_DIR/"$op".log 2>&1
```
