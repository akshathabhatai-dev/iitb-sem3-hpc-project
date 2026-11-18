# converge

- machine: `rtx4060-laptop_ultra9-185h`
- written: 2026-11-18 12:40
- command: `uv run python -m tools.query_results --suite converge --cols epoch train_s_cum train_loss val_acc val_set sm_clock_median`

```
           config  epoch  train_s_cum  train_loss  val_acc    val_set  sm_clock_median
         baseline      1         1101       3.591   0.5116 subset5000             1890
         baseline      2         2092       2.401    0.681 subset5000             1860
         baseline      3         3134       2.161   0.7528 subset5000             1860
         baseline      4         4204       2.054    0.769 subset5000             1860
         baseline      5         5274       2.011   0.7744 subset5000             1860
         baseline      5         5274         NaN    0.767       full              NaN
  stage1a_workers      1        787.8       3.594   0.5566 subset5000             1710
  stage1a_workers      2         1496       2.405   0.6842 subset5000             1710
  stage1a_workers      3         2181       2.161   0.7472 subset5000             1710
  stage1a_workers      4         2864       2.059   0.7672 subset5000             1695
  stage1a_workers      5         3562       2.013    0.771 subset5000             1695
  stage1a_workers      5         3562         NaN   0.7667       full              NaN
stage2a_uint8_gpu      1        670.5       3.611   0.4832 subset5000             1650
stage2a_uint8_gpu      2         1315       2.411   0.6986 subset5000             1665
stage2a_uint8_gpu      3         1959       2.164   0.7406 subset5000             1665
stage2a_uint8_gpu      4         2603       2.061   0.7734 subset5000             1665
stage2a_uint8_gpu      5         3247       2.015   0.7722 subset5000             1665
stage2a_uint8_gpu      5         3247         NaN   0.7665       full              NaN
   stage2b_shards      1        655.1       3.642   0.5032 subset5000             1665
   stage2b_shards      2         1296       2.455   0.6594 subset5000             1680
   stage2b_shards      3         1938       2.206   0.7246 subset5000             1680
   stage2b_shards      4         2579       2.094   0.7586 subset5000             1680
   stage2b_shards      5         3221       2.047   0.7592 subset5000             1680
   stage2b_shards      5         3221         NaN   0.7533       full              NaN
 stage1b_prefetch      1        666.4       3.597   0.5488 subset5000             1680
 stage1b_prefetch      2         1309       2.405   0.6876 subset5000             1680
 stage1b_prefetch      3         1953       2.162   0.7384 subset5000             1680
 stage1b_prefetch      4         2597       2.058   0.7696 subset5000             1680
 stage1b_prefetch      5         3241       2.014    0.773 subset5000             1680
 stage1b_prefetch      5         3241         NaN   0.7655       full              NaN
   stage3a_nosync      1          602        3.65   0.5432 subset5000             1680
   stage3a_nosync      2         1184       2.459   0.6522 subset5000             1680
   stage3a_nosync      3         1767       2.209   0.7226 subset5000             1680
   stage3a_nosync      4         2349       2.096    0.751 subset5000             1680
   stage3a_nosync      5         2931       2.048   0.7514 subset5000             1680
   stage3a_nosync      5         2931         NaN   0.7519       full              NaN
     stage3b_tf32      1          494       3.641   0.4666 subset5000             1785
     stage3b_tf32      2        980.1       2.457   0.6522 subset5000             1770
     stage3b_tf32      3         1466       2.207   0.7296 subset5000             1770
     stage3b_tf32      4         1952       2.095   0.7566 subset5000             1770
     stage3b_tf32      5         2439       2.047    0.758 subset5000             1770
     stage3b_tf32      5         2439         NaN   0.7533       full              NaN
```

```
mean per config (epoch: also min / max / cv across repeats)
                   runs  epoch  epoch_min  epoch_max  epoch_cv  train_s_cum  train_loss  val_acc  sm_clock_median
config                                                                                                           
baseline              6  3.333          1          5    0.4899         3513       2.444   0.7093             1866
stage1a_workers       6  3.333          1          5    0.4899         2409       2.446   0.7155             1704
stage2a_uint8_gpu     6  3.333          1          5    0.4899         2174       2.453   0.7057             1662
stage2b_shards        6  3.333          1          5    0.4899         2152       2.489   0.6931             1677
stage1b_prefetch      6  3.333          1          5    0.4899         2168       2.447   0.7138             1680
stage3a_nosync        6  3.333          1          5    0.4899         1961       2.493   0.6954             1680
stage3b_tf32          6  3.333          1          5    0.4899         1628       2.489   0.6861             1773
```
