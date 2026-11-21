# machine_roofline

- machine: `rtx3000-ada-laptop_ultra9-185h`
- written: 2026-11-15 17:29
- command: `uv run python -m tools.query_results --suite machine_roofline --cols kind mode n tflops gbps mem_clock_median sm_clock_median`

```
kind      mode    n  tflops  gbps  mem_clock_median  sm_clock_median
gemm fp32_ieee 1024   7.062   NaN              5471             1425
gemm fp32_ieee 2048   7.375   NaN              5471             1335
gemm fp32_ieee 4096   7.809   NaN              5471             1335
gemm fp32_ieee 6144   7.064   NaN              5471             1215
gemm fp32_ieee 8192   8.948   NaN              5471             1245
gemm      tf32 1024   15.24   NaN              5471             1545
gemm      tf32 2048   20.33   NaN              5471             1410
gemm      tf32 4096   22.25   NaN              5471             1335
gemm      tf32 6144   21.27   NaN              5471             1230
gemm      tf32 8192   21.31   NaN              5471             1230
gemm      bf16 1024   36.07   NaN              5471             1620
gemm      bf16 2048   41.37   NaN              5471             1530
gemm      bf16 4096   43.51   NaN              5471             1290
gemm      bf16 6144   42.32   NaN              5471             1245
gemm      bf16 8192   41.68   NaN              5471             1245
gemm      fp16 1024    34.1   NaN              5471             1530
gemm      fp16 2048   39.83   NaN              5471             1485
gemm      fp16 4096   41.93   NaN              5471             1230
gemm      fp16 6144   40.71   NaN              5471             1170
gemm      fp16 8192   40.15   NaN              5471             1215
dram      copy   64     NaN 202.3              7801             1980
dram     triad   64     NaN 224.5              7801             1980
dram      copy  256     NaN 218.7              7801             1980
dram     triad  256     NaN 224.8              7801             1980
dram      copy 1024     NaN 219.7              7801             1980
dram     triad 1024     NaN 227.4              7801             1980
```
