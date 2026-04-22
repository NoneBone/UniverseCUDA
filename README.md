# universe_cuda_best_practicie

This repository has deployed 7 courses by [Bird](https://space.bilibili.com/218427631/lists/4695308?type=series)， while flash attn is a separate `python + cu` test， and other experiments are configured and compiled using `cmake`.

## 1. config and compile

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cd ./build
cmake --build . -j$(nproc)
```

# 2. run file
```sh
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
```
# 3. thread idx when debug
```
block (5,0,0) thread (3,0,0)
```
