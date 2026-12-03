"""V2 scale engine: 百万级多语言代码预训练数据引擎（`src/scale/`）。

本包与 V1 的三条红线完全隔离：不 import 任何 V1 封板模块的行为分支、不读写
`data/curated/` 与 `reports/`、不污染默认依赖。重型框架（datatrove / pyspark /
ray / faiss）**必须**在函数内部懒加载，使 CI 只装 `.[dev]` 也能 import 本包。
"""
