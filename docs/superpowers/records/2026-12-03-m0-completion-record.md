# M0 完成记录：V1 封板、`[scale]` 依赖隔离与三语言离线 Fixture

> **日期**：2026-12-03
> **所属里程碑**：V2 `src/scale/` 大规模数据引擎 · **M0（0.5 天）**
> **对应设计规范**：[2026-12-03-code-data-engine-v2-scale-design.md](../specs/2026-12-03-code-data-engine-v2-scale-design.md)（§1.2 验收项 1、§2 目录与依赖、§5 M0 行）
> **状态**：✅ 已完成，`pytest` 全绿

本文是 M0 的独立收口记录。设计规范正文只保留「已完成」标记，交付细节、验收证据与对 M1 的契约约束全部收纳在此，避免规范文档被实施细节稀释。

---

## 1. 交付概览

| # | 交付项 | 状态 | 产物 |
| :--- | :--- | :--- | :--- |
| 1 | 给 V1 打回滚标签 `v1.0-posttrain-ablation` | ✅ | Git tag（已存在于版本库） |
| 2 | `pyproject.toml` 新增 `[project.optional-dependencies] scale` 分组 | ✅ | [pyproject.toml](../../../pyproject.toml#L46-L59) |
| 3 | 三语言微型离线 Fixture + 标签清单 + 覆盖度闸门 | ✅ | [tests/fixtures/scale_sample/](../../../tests/fixtures/scale_sample/README.md) |

### 1.1 三项交付各自解决的问题

1. **V1 封板标签**：V2 全程不许改 V1 代码，`v1.0-posttrain-ablation` 是唯一回滚点。更重要的是 —— M2 要在 V1 同源的 `24,497` 条 `code-data-engine` 样本上做「V1 `dedup.py`（2,375s） vs V2 `semdedup_faiss.py`」的回归提速对比，**没有这个 tag 就没有干净、可复现的对照基线**。
2. **`[scale]` 依赖分组**：把 `datatrove` / `pyspark` / `ray` / `faiss` / `modelscope` 等重型框架隔离在可选依赖里。CI 只装 `.[dev]`（`pytest` 必须保持全绿），云端 `cde-scale` 环境才装 `.[dev,scale]`；源码内这些框架一律懒加载 + `pytest.importorskip`，否则 CI 会因缺依赖直接红。
3. **离线 Fixture**：M1 的 5 个模块（Stage 0 摄入 + Stage 1 清洗）全部要在**不联网、不装重型依赖**的前提下可测。这份 90 条样本是 `pytest` CI 里判定「清洗规则到底有没有生效」的唯一事实来源。

---

## 2. 验收结果

```text
$ pytest -q
148 passed, 1 skipped in 21.13s

$ ruff check .
仅剩 V1 scripts/ 下 5 条既有告警，M0 新增文件零告警
```

| 指标 | 基线（M0 开工前） | M0 收口后 | 增量 |
| :--- | ---: | ---: | ---: |
| 测试通过数 | 130 | **148** | +18 |
| 跳过数 | 1 | 1 | 0 |
| 全套耗时 | 19.53s | 21.13s | **+1.6s** |
| 新增重型依赖 | — | 0 | 纯标准库 |

18 条新增测试全部在 `tests/test_scale_fixtures.py`，单文件跑完 `0.74s`。

---

## 3. 交付 2 详解：`[scale]` 可选依赖组

与设计规范 §2 规划**逐项一致**，共 9 项：

| 依赖 | 用途 | 使用阶段 |
| :--- | :--- | :--- |
| `polars>=1.0` | 外存流式 DataFrame 兜底（PySpark 降级路径） | Stage 2A |
| `tree-sitter>=0.22` | 语法树解析底座 | Stage 1 R4 |
| `tree-sitter-language-pack>=0.4` | 三语言 grammar 打包 | Stage 1 R4 |
| `datatrove>=0.3.0` | Stage 1 流式漏斗 + Stage 2B 外存 MinHash | Stage 1 / 2B |
| `pyspark>=3.5.0` | Stage 2A 全局精确去重 + Shuffle/Spill 观测 | Stage 2A |
| `ray[data]>=2.30.0` | Stage 3A/3B CPU+GPU 异构流式推理 | Stage 3 |
| `faiss-cpu>=1.8.0` | Stage 3C SemDeDedup 聚类与簇内检索 | Stage 3C |
| `modelscope>=1.15` | 出口 C 数据集发布（决策 D6） | Stage 4C |
| `psutil>=5.9` | 峰值 RSS / 内存背压采样 | 全阶段 |

配套约束（已写入 `pyproject.toml` 注释）：CI 只跑 `pip install -e ".[dev]"`；云端 `cde-scale`（Python 3.10 + OpenJDK 17）跑 `pip install -e ".[dev,scale]"`；上述框架在源码中**必须懒加载**，测试中**必须 `pytest.importorskip`**。

---

## 4. 交付 3 详解：三语言离线 Fixture

### 4.1 规模

**Python 30 / JavaScript 30 / C++ 30 = 90 条，合计 91,173 B（≈89 kB）。**

| 语言 | `keep` | `keep_redacted` | `drop` | 小计 |
| :--- | ---: | ---: | ---: | ---: |
| `python` | 8 | 6 | 16 | 30 |
| `javascript` | 8 | 6 | 16 | 30 |
| `cpp` | 10 | 4 | 16 | 30 |
| **合计** | **26** | **16** | **48** | **90** |

### 4.2 目录结构

```text
tests/fixtures/scale_sample/
├── README.md            # 契约与用法（规则词表、四条使用约定、如何新增样本）
├── manifest.jsonl       # 90 行标签清单：路径 / 哈希 / 期望决策 / 触发规则 / 理由
├── _build_fixture.py    # 幂等构建器：写样本 + 从磁盘字节重算 size 与 sha256
├── python/              # py_001 … py_030
├── javascript/          # js_001 … js_030
└── cpp/                 # cpp_001 … cpp_030
```

### 4.3 `manifest.jsonl` 字段

| 字段 | 说明 |
| :--- | :--- |
| `sample_id` / `lang` / `path` | 标识与文件位置 |
| `repo_name` / `repo_path` | **模拟**的仓库溯源，对应 `CodeFileRecord` 同名字段；**R1 路径规则读这两个字段** |
| `license` | 协议声明，供 R1 白名单判定 |
| `encoding` | `utf-8` 或 `raw-bytes`（后者为故意损坏的字节） |
| `size_bytes` / `content_sha256` | 构建器实测，作为防漂移基准 |
| `duplicate_group` | 重复组名，非重复为 `null` |
| `expected.decision` | `keep` / `keep_redacted` / `drop` |
| `expected.rules` | 触发（或应当触发）的规则 ID 列表 |
| `expected.notes` | 一句话解释标签理由 |

### 4.4 规则覆盖：28 个规则 ID，6 级 × 3 语言全覆盖

| 规则 ID | 覆盖样本 |
| :--- | :--- |
| `alpha_frac` | `js_012`, `cpp_030` |
| `avg_line_len` | `js_013` |
| `base64_heavy` | `py_017`, `js_010`, `cpp_023` |
| `cpp_copyright_only` | `cpp_006` |
| `cpp_macro_only` | `cpp_007` |
| `dup_5gram_ratio` | `py_024`, `js_022`, `cpp_018` |
| `exact_duplicate` | `py_007`, `js_005`, `cpp_005` |
| `generated_marker` | `py_012`, `py_013`, `js_009`, `js_014`, `cpp_009` |
| `hex_dump_heavy` | `py_029`, `js_030`, `cpp_026` |
| `invalid_utf8` | `py_016`, `js_025`, `cpp_021` |
| `license_not_whitelisted` | `py_015`, `js_015`, `cpp_013` |
| `max_line_len` | `py_025`, `cpp_011` |
| `minified_single_line` | `js_006`, `cpp_012` |
| `py_data_dump` | `py_026` |
| `py_no_effective_code` | `py_028` |
| `py_stub_only` | `py_008` |
| `py_too_short` | `py_009` |
| `redact_aws_key` | `py_018`, `js_016`, `cpp_014` |
| `redact_email` | `py_022`, `js_019`, `cpp_017` |
| `redact_github_token` | `py_019`, `js_017`, `cpp_015` |
| `redact_ipv4` | `py_023`, `js_019`, `cpp_017` |
| `redact_jwt` | `js_020` |
| `redact_openai_key` | `py_020`, `js_018` |
| `redact_private_key` | `py_021`, `cpp_016` |
| `redact_webhook_url` | `js_021` |
| `size_too_small` | `py_010`, `js_026`, `cpp_022`, `cpp_028` |
| `tree_sitter_error_ratio` | `py_011`, `js_011`, `js_029`, `cpp_010` |
| `vendor_path` | `py_014`, `js_007`, `js_008`, `js_009`, `cpp_008` |

**覆盖闸门**：6 个漏斗级别（R1 路径许可证 / R2 行长形态 / R3 编码健康度 / R4 语法 / R5 重复度 / R6 安全与 PII）× 3 种语言 = **18 个覆盖格全满**。

### 4.5 防误杀样本（4 条，`keep`）

这批样本是**反向断言**，专门用来证明 R4 语法阈值不会把合法方言当垃圾删掉。实现时不得为了让测试变绿而改它们的标签：

| 样本 | 方言特性 |
| :--- | :--- |
| `py_005` | PEP 634 `match` / `case` 结构模式匹配 |
| `py_027` | 海象运算符 `:=` 与位置限定参数（`/`） |
| `js_028` | JSX 写在 `.js` 文件里 |
| `cpp_025` | C++20 `concepts` / `requires` |

---

## 5. 闸门测试清单（18 条）

`tests/test_scale_fixtures.py`，纯标准库，`0.74s`，四类闸门：

### 5.1 结构闸门（3 条）

| 测试 | 断言内容 |
| :--- | :--- |
| `test_manifest_shape` | 每行必备 11 个键，`expected` 三键齐全，`notes` 非空 |
| `test_sample_ids_and_paths_are_unique` | `sample_id` 与 `path` 各自全局唯一 |
| `test_every_language_has_the_expected_sample_count` | 三语言各 30 条 |

### 5.2 一致性闸门（2 条）

| 测试 | 断言内容 |
| :--- | :--- |
| `test_recorded_bytes_match_disk` | 每条 `size_bytes` 与 `content_sha256` 必须与磁盘字节逐一吻合；手改样本不重跑构建器即红 |
| `test_utf8_samples_decode_cleanly` | 非 `invalid_utf8` 样本必须能严格 UTF-8 解码 |

### 5.3 覆盖度闸门（3 条）

| 测试 | 断言内容 |
| :--- | :--- |
| `test_decision_vocabulary` | 决策三值合法；纯 `keep` 不带规则；`drop` / `keep_redacted` 必须带规则 |
| `test_all_rules_are_known` | 不得出现词表外的规则 ID |
| `test_all_six_levels_covered_for_all_languages` | 18 个「级别 × 语言」覆盖格全满 |
| `test_every_rule_has_a_sample` | 28 个规则每个至少一条样本 |

### 5.4 语义闸门（10 条）

| 测试 | 断言内容 |
| :--- | :--- |
| `test_invalid_utf8_samples_really_fail_to_decode` | 3 条编码损坏样本必须真的抛 `UnicodeDecodeError` 且 `encoding == "raw-bytes"` |
| `test_duplicate_groups_are_whitespace_equal` | 三组重复对：空白归一化后相等、**字节不等**、且恰好一条标 `exact_duplicate` |
| `test_redaction_samples_contain_their_sentinel` | 每条 R6 样本必须真的含对应敏感串（`AKIA[0-9A-Z]{16}`、`ghp_` + 36 位等） |
| `test_vendor_path_labels_match_a_vendored_repo_path` | `repo_path` 必须落在 `node_modules/` `dist/` `build/` `vendor/` `third_party/` 或 `.min.js` |
| `test_generated_marker_labels_contain_a_marker` | 正文必须含 `generated by` / `do not edit` 等横幅 |
| `test_license_labels_match_the_whitelist_decision` | 非宽松协议与 `license_not_whitelisted` 标签互推 |
| `test_size_too_small_samples_are_under_the_floor` | `< 100 B` |
| `test_python_syntax_error_samples_do_not_compile` | Python 是 stdlib 能解析的唯一语言，用 `compile()` 钉死 R4 样本确实 `SyntaxError` |
| `test_fixture_stays_small_enough_for_ci` | 总量 `< 512 kB`，单样本 `< 64 kB` |

> 重复对为什么不能字节相同：B 件只在非空行末尾多几个空格。这样一对样本「**归一化后相等、字节不相等**」，验的是 L1「先归一化空白再算 `sha256`」的契约（规范 §3.4），而不是一个平凡的字节比较。

---

## 6. 对 M1 的三条硬约束

M0 把这三条固化进了 Fixture，M1 实现时不得违背：

1. **R1 路径规则读 `repo_path`，不是 fixture 的 `path`。**
   样本文件为可读性平铺在 `python/` 等目录下，而 `node_modules/`、`third_party/`、`.min.js` 这类判定依赖 manifest 里**模拟**的仓库内路径。写错字段会让路径过滤整体失效，却仍有测试变绿 —— 这是最隐蔽的坑。

2. **R6 是唯一「不淘汰文档」的级别。**
   密钥 / PII 命中后 `decision` 必须为 `keep_redacted`，而不是 `drop`。闸门已双向断言：`drop` 不得携带 R6 规则、`keep_redacted` 必须携带 R6 规则。杜绝「把泄露密钥的文件整条删掉」这种既丢数据又偏离设计的做法（规范 §3.3 第 6 级明确要求「保留文档不误杀，记录命中统计」）。

3. **非 UTF-8 样本以 `raw-bytes` 存放，`bytes.decode("utf-8")` 必须失败。**
   这是 Stage 0 必须做编码兜底（解码错误策略 + 坏样本计数器，规范 §6.2 第 3 条）的直接证据；同时说明 `content` **不能无条件直接写入 Parquet 的 `string` 列**，摄入阶段必须先清洗字节。

---

## 7. M0 过程中发现并修复的缺陷

| 缺陷 | 后果 | 修复 |
| :--- | :--- | :--- |
| `py_029` 的 hex dump 行漏了 `# ` 前缀 | 该样本会被标成 `hex_dump_heavy`，实际却是**语法错误**文件 —— 等于 `hex_dump_heavy` 在 Python 侧从未被真正测到（R4 会先拦掉） | 补上前缀并重新生成，重算哈希后全绿 |
| `ruff` 会去 lint 这些**故意写坏**的 fixture | 新增 90 个坏样本后 `ruff check` 冒出 2,605 条告警，把真问题彻底淹没；构建器里 90 处 `dict()` 也被报 `C408` | `pyproject.toml` 增加 `[tool.ruff] exclude = ["tests/fixtures"]`（fixture 是数据不是源码） |
| 构建器缺 `lang` 字段注入 | 首次运行 `KeyError: 'lang'` | 改为按 `(lang, entries)` 分组遍历，语言由分组拥有，避免复制粘贴时错标语言 |

---

## 8. 已知偏差（如实登记）

> ⚠️ 规范 §1.2 验收项 1 要求 `pytest` **`< 10s`**，当前全套 **21.13s**。

- 该偏差**继承自 V1**，非 M0 引入：V1 封板时即为 19.53s，M0 仅增量 1.6s。
- 收敛手段（给 Stage 3 e2e 冒烟加 `-m slow` 标记并从默认集合剔除、拆掉昂贵的 GPU/推理相关冒烟）留待 **M4 收口**时统一处理，不在 M0 夹带改动。
- 判断依据：M0 的验收标准是「`pytest` CI 保持**全绿**」，绿灯已达成；耗时指标是规范 §1.2 的长期目标，与 M0 的交付项无直接关联。

---

## 9. 变更文件清单

| 文件 | 变更 |
| :--- | :--- |
| `pyproject.toml` | 新增 `[project.optional-dependencies] scale`（9 项）与 `[tool.ruff] exclude` |
| `.gitattributes` | 新增 `tests/fixtures/scale_sample/** -text`，禁止 Git 对 fixture 做任何换行/编码转换 |
| `tests/fixtures/scale_sample/` | 新增（90 条样本 + `manifest.jsonl` + `README.md` + `_build_fixture.py`） |
| `tests/test_scale_fixtures.py` | 新增（18 条闸门测试） |
| `docs/superpowers/specs/2026-12-03-code-data-engine-v2-scale-design.md` | M0 行标记完成并指向本记录 |

### 9.1 为什么 `.gitattributes` 那条规则不能删

`manifest.jsonl` 记录了每条样本的**内容 SHA-256**，且其中 3 条样本含**故意损坏的字节**。任何 EOL 重编码都会同时造成两个后果：哈希全部失效（一致性闸门直接红）、`invalid_utf8` 用例被破坏。已验证 `git check-attr` 对 fixture 返回 `text: unset`。

---

## 10. 复现与日常维护

```bash
# 1. 重新生成 fixture（改了样本或标签后必须执行，构建器幂等）
python tests/fixtures/scale_sample/_build_fixture.py

# 2. 只跑 fixture 闸门（0.74s）
pytest tests/test_scale_fixtures.py -q

# 3. 全套（21.13s）
pytest -q

# 4. 校验 Git 不会改写 fixture 字节
git check-attr text eol -- tests/fixtures/scale_sample/manifest.jsonl
```

**日常纪律**：

- 新增样本时在 `_build_fixture.py` 的 `PYTHON_SAMPLES` / `JS_SAMPLES` / `CPP_SAMPLES` 里加一条 `dict(...)`：`sample_id` + `slug` 决定文件名，语言由所在分组决定，样本正文（`body`）**必须顶格写（第 0 列）**。
- **不要手改 `manifest.jsonl`**，它由构建器生成。
- 新增清洗规则时同步补样本，否则 `test_every_rule_has_a_sample` 与覆盖度闸门会失败 —— 这是刻意设计的：规则没有样本就等于没有被测。

---

## 11. 下一步（M1）

M0 解锁的是 M1 的五个模块，建议实现顺序：

| 顺序 | 模块 | 为什么排这个位置 | 能否纯本地开发 |
| :--- | :--- | :--- | :--- |
| 1 | `src/scale/schemas.py` | 定 `CodeFileRecord` 11 列契约，下游全吃这一份，定错全返工 | ✅ 可以 |
| 2 | `src/scale/sharded_io.py` | 原子写 + `.done` + 内容寻址 manifest + `--resume`，M2/M3/M4 全部复用 | ✅ 可以 |
| 3 | `src/scale/ingest.py` | Stage 0，需要 HF 网络，可用本地 fixture 模拟 | ⚠️ 逻辑可，真数据需云 |
| 4 | `src/scale/tree_sitter_utils.py` | Stage 1 R4 依赖 `tree-sitter-language-pack` | ⚠️ 需装 `[scale]` |
| 5 | `src/scale/code_cleaner.py` | Stage 1 六级漏斗，直接吃本 Fixture | ⚠️ 需装 `[scale]` |

前两个模块纯本地可写可测，**不需要开云机器**；第 3～5 个模块的验收（5 万条烟雾 + `kill -9` 断点续跑）才是第一次需要 Linux 环境的节点。
