### S7. Unsupported (implementation, rank config, shape)

Rows the baseline cannot run (counted over distributions x token counts x seeds).

| impl | rank_cfg | shape | rows |
|---|---|---|---|
| b4_multi_copies | fixed_128 | k_v | 84 |
| b4_multi_copies | mixed_8_16_32_64_128 | k_v | 84 |
| b4_multi_shared | fixed_128 | k_v | 84 |
| b4_multi_shared | mixed_8_16_32_64_128 | k_v | 84 |
