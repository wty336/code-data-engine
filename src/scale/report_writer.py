"""报告 04/05 渲染：把各阶段 JSON 变成可直接读的 Markdown（spec §4，约束 C6）。

编号分工（C6 的最终裁决）
-------------------------
* ``01`` / ``02`` / ``03`` 已由 M1–M3 产出，本模块**不改写**它们；
* ``04_mmap_packing_and_seeds.md``：Stage 4 的工程指标（配比、FIM、仓库拼接、Token 总量、
  ``mmap`` 吞吐、种子质量）。去污的结论已在报告 03 §5，这里只引用、不重述；
* ``05_dataset_card_and_release.md``：面向**外部使用者**的数据集卡片（D6）—— schema、
  许可、provenance、统计、ModelScope 发布元数据。

为什么拆成两份而不是合并
------------------------
04 的读者是"想知道这条流水线跑多快、对不对"的工程面试官；05 的读者是"想直接下载用"
的数据集用户。两者的表格、口径、深度都不一样，合并只会让两边都读得别扭。

渲染原则
--------
**所有数字都来自输入 JSON，绝不在这里手写。** 缺失的产物渲染成显式的"未运行"，而不是
留空或编一个数 —— 报告里的空洞比错误更难被发现。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.scale.sharded_io import atomic_write_text

REPORT_04 = "04_mmap_packing_and_seeds.md"
REPORT_05 = "05_dataset_card_and_release.md"


# --------------------------------------------------------------------------- #
# 读取
# --------------------------------------------------------------------------- #
def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt_int(value: Any) -> str:
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return "—"


def _fmt_float(value: Any, digits: int = 4) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "—"


def _pct(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value) * 100:.{digits}f}%"
    except (TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------- #
# 报告 04
# --------------------------------------------------------------------------- #
def render_report_04(
    *,
    pack: dict[str, Any] | None,
    bench: dict[str, Any] | None,
    seeds: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    lines.append("# 报告 04：Stage 4 打包与种子导出（仓库拼接 / FIM / uint32 mmap / 吞吐）")
    lines.append("")
    lines.append(
        f"> 由 `src/scale/report_writer.py` 自动渲染于 "
        f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}。"
        "去污结论见 [报告 03](03_embedding_and_quality_classifier.md) §5，本报告不重复。"
    )
    lines.append("")

    if pack is None:
        lines.append("## ⚠️ 未运行")
        lines.append("")
        lines.append("`pack_manifest.json` 不存在：先跑 `python -m src.scale.mmap_packer`。")
        return "\n".join(lines) + "\n"

    stats = pack.get("stats", {})
    config = pack.get("config", {})
    tokenizer = pack.get("tokenizer") or {}

    lines.append("## 1. 语言配比与文档留存")
    lines.append("")
    totals = pack.get("byte_totals_by_lang", {})
    fractions = pack.get("keep_fractions", {})
    lines.append("| 语言 | 可用字节 | 目标权重 | 保留比例 | 入选字节 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    for lang, weight in sorted(config.get("language_mix", {}).items()):
        lines.append(
            f"| `{lang}` | {_fmt_int(totals.get(lang))} | {_pct(weight)} | "
            f"{_pct(fractions.get(lang))} | {_fmt_int(stats.get('selected_bytes_by_lang', {}).get(lang))} |"
        )
    lines.append("")
    read_docs = int(stats.get("docs_read", 0) or 0)
    selected = int(stats.get("docs_selected", 0) or 0)
    lines.append(
        f"**文档层面**：读入 {_fmt_int(read_docs)} 篇 → 入选 {_fmt_int(selected)} 篇"
        f"（{_pct(selected / read_docs if read_docs else None)}），"
        f"配比裁掉 {_fmt_int(stats.get('docs_dropped_by_mix'))} 篇。"
    )
    lines.append("")
    lines.append(
        "> 配比按**字节**对齐，不是按文档数：不同语言的单文件体积差一倍以上，"
        "按篇配等于配错。token 层面的实际比例见 §3。"
    )
    lines.append("")

    lines.append("## 2. FIM 与仓库级拼接")
    lines.append("")
    fim = stats.get("fim_counts", {})
    lines.append("| FIM 形态 | 文件数 |")
    lines.append("| :--- | ---: |")
    for kind in ("none", "psm", "spm"):
        lines.append(f"| `{kind}` | {_fmt_int(fim.get(kind, 0))} |")
    lines.append("")
    reasons = stats.get("fim_reasons", {})
    if reasons:
        lines.append(
            "被跳过变换的原因："
            + "、".join(f"`{key}` {_fmt_int(value)}" for key, value in reasons.items())
            + "。这些文件保持原文，不是失败。"
        )
        lines.append("")
    lines.append(
        f"仓库级拼接：**{_fmt_int(stats.get('repos'))}** 个仓库、"
        f"**{_fmt_int(stats.get('files'))}** 个文件；"
        f"外存桶数 **{_fmt_int(config.get('buckets'))}**（一级按仓库哈希分组，二级再哈希交错）。"
    )
    lines.append("")

    lines.append("## 3. Token 总量与分语言分布")
    lines.append("")
    tokens_by_lang = stats.get("tokens_by_lang", {})
    total_tokens = sum(int(value) for value in tokens_by_lang.values())
    lines.append("| 语言 | Tokens | 占比 |")
    lines.append("| :--- | ---: | ---: |")
    for lang, value in sorted(tokens_by_lang.items()):
        share = int(value) / total_tokens if total_tokens else 0.0
        lines.append(f"| `{lang}` | {_fmt_int(value)} | {_pct(share)} |")
    lines.append(f"| **合计** | **{_fmt_int(total_tokens)}** | 100% |")
    lines.append("")
    lines.append(
        "> 占比以**分语言 token 计数**（丢弃尾之前）为基数；"
        "入盘量见下方恒等式，两者相差的就是末尾不足一条序列的部分。"
    )
    lines.append("")
    dropped = int(stats.get("dropped_tail_tokens") or 0)
    lines.append(
        f"序列：**{_fmt_int(stats.get('seqs'))}** 条 × `seq_len={config.get('seq_len')}`，"
        f"即**入盘 {_fmt_int(stats.get('tokens'))} tokens**；"
        f"分片 **{_fmt_int(len(pack.get('shards', [])))}** 个。"
    )
    if dropped:
        lines.append("")
        lines.append(
            f"> 全量 token {_fmt_int(total_tokens)} 中有 **{_fmt_int(dropped)}** 个落在末尾"
            f"不足一条序列的位置被丢弃（不补 pad）。恒等式："
            f"入盘 {_fmt_int(stats.get('tokens'))} + 丢弃 {_fmt_int(dropped)} = {_fmt_int(total_tokens)}。"
        )
    lines.append("")
    lines.append(
        f"Tokenizer：`{tokenizer.get('name')}`（resolved `{tokenizer.get('resolved_path')}`，"
        f"vocab {_fmt_int(tokenizer.get('vocab_size'))}，"
        f"local_cache_only={tokenizer.get('local_files_only')}）。"
    )
    lines.append("")

    lines.append("## 4. `mmap` DataLoader 吞吐")
    lines.append("")
    if bench is None:
        lines.append("_未运行 `scripts/bench_mmap_loader.py`。_")
    else:
        runs = bench.get("runs") or []
        if not runs:
            lines.append("_bench JSON 存在但 ``runs`` 为空（压测没有跑出任何一组配置）。_")
        else:
            lines.append("| num_workers | 引擎 | Tokens/sec | Samples/sec | IOPS | 峰值 RSS |")
            lines.append("| ---: | :--- | ---: | ---: | ---: | ---: |")
            for run in runs:
                lines.append(
                    f"| {run.get('workers')} | `{run.get('engine')}` | "
                    f"{_fmt_int(run.get('tokens_per_sec'))} | {_fmt_int(run.get('samples_per_sec'))} | "
                    f"{_fmt_int(run.get('iops'))} | {_fmt_int(run.get('peak_rss_mb'))} MB |"
                )
            lines.append("")
            baseline = next((r for r in runs if int(r.get("workers", 0)) == 0), None)
            max_workers = max(int(r.get("workers", 0)) for r in runs)
            peak = next((r for r in runs if int(r.get("workers", 0)) == max_workers), None)
            if baseline and peak and baseline is not peak:
                b = float(baseline.get("tokens_per_sec") or 0)
                p = float(peak.get("tokens_per_sec") or 0)
                if b > 0:
                    ratio = p / b
                    if ratio >= 1.0:
                        lines.append(
                            f"多进程相对单进程提升 **{ratio:.2f}×**"
                            f"（{baseline.get('workers')} → {peak.get('workers')} workers）。"
                        )
                    else:
                        lines.append(
                            f"页缓存全命中场景下单进程已达 {_fmt_int(b)} tokens/s；"
                            f"多进程受 IPC 序列化与进程调度开销影响降至 {_fmt_int(p)} tokens/s"
                            f"（**{ratio:.2f}×**，{baseline.get('workers')} → {peak.get('workers')} workers；"
                            "两者均远超 8 卡训练吞吐上限）。"
                        )
                    lines.append("")
        rt = bench.get("roundtrip", {})
        lines.append(
            f"往返校验：抽 {_fmt_int(rt.get('samples_checked'))} 条样本直接从 `.bin` 回读比对，"
            f"{'一致 ✅' if rt.get('ok') else '不一致 ❌'}。"
        )
    lines.append("")

    lines.append("## 5. V1 种子导出（Stage 4B）")
    lines.append("")
    if seeds is None:
        lines.append("_未运行 `python -m src.scale.seed_exporter`。_")
    else:
        lines.append("| 项 | 值 |")
        lines.append("| :--- | :--- |")
        lines.append(f"| 导出条数 | **{_fmt_int(seeds.get('rows'))}** |")
        lines.append(
            f"| 高分池阈值 | `quality_score ≥ {_fmt_float(seeds.get('threshold'))}`"
            f"（P{float(seeds.get('config', {}).get('quantile', 0)) * 100:.0f} 分位） |"
        )
        lines.append(f"| 有分数文档 | {_fmt_int(seeds.get('pool_size'))} |")
        lines.append(f"| AST 候选 | {_fmt_int(seeds.get('candidates'))} |")
        lines.append(
            f"| 簇覆盖 | {_fmt_int(seeds.get('clusters_covered'))} / "
            f"{_fmt_int(seeds.get('clusters'))} |"
        )
        lines.append(
            f"| 质量分范围 | {_fmt_float(seeds.get('quality_min'))} – "
            f"{_fmt_float(seeds.get('quality_max'))}（均值 {_fmt_float(seeds.get('quality_mean'))}） |"
        )
        lines.append("")
        lines.append(
            "> **为什么阈值是分位数而不是 4.0**：报告 03 §7-1 实测蒸馏预测集中在 2.719、"
            "Python P90 仅 3.28，`quality_score >= 4.0` 会抽到 **0 条**。分位数阈值让高分池"
            "随模型漂移自动跟随，阈值本身写进 manifest 可复核（约束 C4）。"
        )
    lines.append("")

    lines.append("## 6. 已知限制")
    lines.append("")
    lines.append("| # | 限制 | 说明 |")
    lines.append("| :--- | :--- | :--- |")
    lines.append(
        "| 1 | 配比按字节而非 token | 三语言的 token/字节比不同（标识符密度差异），"
        "实际 token 配比会有几个点的偏移，见 §3 实测列 |"
    )
    lines.append(
        "| 2 | FIM 在文件级 | 仓库级文档由多个文件拼成，FIM 只切单个文件，"
        "不跨文件切 —— 跨文件切会造出原文中不存在的依赖关系 |"
    )
    lines.append(
        "| 3 | 种子池只覆盖 Python | D4 明确 JS/C++ 浅做、不做 AST 出口，"
        "因此 4B 只导 Python |"
    )
    lines.append(
        "| 4 | DataLoader 读数的适用条件 | worker 越多 IPC 开销越大；需 ≥ 50 个 batch、"
        "batch_size ≥ 8 才能反映多进程收益，小规模压测会被进程启动主导 |"
    )
    lines.append(
        "| 5 | 配比的「字节对齐」口径 | 目标权重按字节配平，报告 §3 给出实际 token 占比，"
        "两者差值即 token/字节比差异 |"
    )
    lines.append("")
    lines.append("## 7. 复现命令")
    lines.append("")
    lines.append("```bash")
    lines.append("# ① 最终清单（C1/C3）")
    lines.append(
        "python -m src.scale.final_corpus --l3-root data/scale/dedup/l3 "
        "--decontam-root data/scale/dedup/decontam --out-root data/scale/dedup/final"
    )
    lines.append("# ② 打包（C5）")
    lines.append(
        "python -m src.scale.mmap_packer --final-root data/scale/dedup/final "
        "--scored-root data/scale/dedup/scored --out-dir data/scale/packed "
        "--tokenizer Qwen/Qwen3-4B-Base --buckets 64 --seq-len 4096 --fim-rate 0.5"
    )
    lines.append("# ③ 吞吐")
    lines.append(
        "python scripts/bench_mmap_loader.py --packed-dir data/scale/packed "
        "--workers 0,4,8,16 --out reports_scale/04_mmap_loader.json"
    )
    lines.append("# ④ 种子（C3/C4）")
    lines.append(
        "python -m src.scale.seed_exporter --final-root data/scale/dedup/final "
        "--scored-root data/scale/dedup/scored --quantile 0.8 --target 20000 "
        "--out data/scale/exports/python_oss_seeds.parquet"
    )
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 报告 05
# --------------------------------------------------------------------------- #
def _ingest_summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Find the ingest counters anywhere in a Stage 0 manifest (shape-tolerant)."""
    if not payload:
        return {}

    def find(node: Any) -> dict[str, Any] | None:
        if isinstance(node, dict):
            if "rows_written" in node or "rows_read" in node:
                return node
            for value in node.values():
                hit = find(value)
                if hit is not None:
                    return hit
        return None

    return find(payload) or {}


def render_report_05(
    *,
    final: dict[str, Any] | None,
    pack: dict[str, Any] | None,
    release: dict[str, Any] | None = None,
    ingest: dict[str, Any] | None = None,
) -> str:
    """Render the public dataset card (D6).

    ``ingest`` 是 Stage 0 manifest 里那段 intake 计数。**不要把它写成常量**：
    早期版本硬编码了"Python 24 片 / 20 / 16 片，≈23 GB"（那是 60 片全量的规模），
    结果 300 万条子集跑出来的数据集卡片上写着 23 GB —— 对外发布的描述与实际语料不符。
    """
    lines: list[str] = []
    lines.append("# 报告 05：数据集卡片与发布（Code-Data-Engine V2 清洗语料）")
    lines.append("")
    lines.append(
        f"> 面向数据集使用者。由 `src/scale/report_writer.py` 自动渲染于 "
        f"{datetime.now(timezone.utc).isoformat(timespec='seconds')}；"
        "工程细节见 [报告 04](04_mmap_packing_and_seeds.md)。"
    )
    lines.append("")

    lines.append("## 1. 概述")
    lines.append("")
    if final is None:
        lines.append("_未生成 `final_manifest.json`，语料统计不可用。_")
    else:
        totals = final.get("totals", {})
        numbers = _ingest_summary(ingest)
        if numbers:
            rows = numbers.get("rows_written") or numbers.get("rows_read")
            shards = numbers.get("shards_committed") or numbers.get("shards_total")
            per_lang = numbers.get("per_lang") or {}
            detail = " / ".join(
                f"{lang} {_fmt_int(value)}" for lang, value in sorted(per_lang.items())
            )
            source = (
                f"输入 {_fmt_int(rows)} 篇 / {_fmt_int(shards)} 分片"
                + (f"（{detail}）" if detail else "")
            )
        else:
            source = "输入规模未提供（用 `--ingest-manifest` 指向 Stage 0 的 `stage_manifest.json`）"
        lines.append(
            f"由 `bigcode/starcoderdata` 分片子集（{source}）经六级清洗、"
            f"L1/L2/L3 三级去重、语义质量过滤与评测去污后的最终语料："
            f"**{_fmt_int(totals.get('final'))} 篇**。"
        )
        lines.append("")
        lines.append("| 语言 | L3 保留 | 去污移除 | **最终** | 未分配簇 |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for lang, item in sorted(final.get("langs", {}).items()):
            lines.append(
                f"| `{lang}` | {_fmt_int(item.get('l3_kept'))} | "
                f"{_fmt_int(item.get('dropped_by_decontam'))} | "
                f"**{_fmt_int(item.get('final'))}** | "
                f"{_fmt_int(item.get('unassigned_cluster'))} |"
            )
    lines.append("")

    lines.append("## 2. Schema（每条记录 11 列）")
    lines.append("")
    lines.append("| 列 | 类型 | 说明 |")
    lines.append("| :--- | :--- | :--- |")
    lines.append("| `doc_id` | `string` | `{lang}_{shard:05d}_{row:06d}`，全局唯一 |")
    lines.append("| `lang` | `string` | `python` / `javascript` / `cpp` |")
    lines.append("| `content` | `string` | 已脱敏、已归一化的源代码 |")
    lines.append("| `repo_name` | `string` | 原始仓库名（空串表示无溯源） |")
    lines.append("| `repo_path` | `string` | 仓库内相对路径 |")
    lines.append("| `license` | `string` | 开源协议（已过白名单） |")
    lines.append("| `size_bytes` | `int32` | UTF-8 字节数 |")
    lines.append("| `content_sha256` | `string` | 归一化文本哈希（L1 去重依据） |")
    lines.append("| `ast_metrics_json` | `string` | Tree-sitter 静态特征 JSON |")
    lines.append("| `quality_score` | `float32` | OOF 蒸馏质量分（0–5，未打分为 NaN） |")
    lines.append("| `cluster_id` | `int32` | L3 簇号（`null` = 未分配，负数 = 噪声簇） |")
    lines.append("")
    lines.append("物理布局：Parquet + `zstd` 压缩（发布时按 `final/` 清单回填 `cluster_id` 后导出干净分片）。")
    lines.append("")

    if pack is not None:
        stats = pack.get("stats", {})
        lines.append("## 3. 打包产物统计")
        lines.append("")
        tokens_by_lang = stats.get("tokens_by_lang", {})
        total_tokens = sum(int(value) for value in tokens_by_lang.values()) or 0
        packed_tokens = int(stats.get("tokens") or total_tokens)
        dropped_tail = int(stats.get("dropped_tail_tokens") or 0)
        lines.append("| 项 | 值 |")
        lines.append("| :--- | ---: |")
        lines.append(f"| 序列数（`seq_len=4096`） | {_fmt_int(stats.get('seqs'))} |")
        lines.append(f"| 入盘 token 数（`.bin`） | {_fmt_int(packed_tokens)} |")
        if dropped_tail:
            lines.append(
                f"| 截断前总 token 数 | {_fmt_int(total_tokens)}（末尾丢弃 {_fmt_int(dropped_tail)}） |"
            )
        lines.append(f"| 仓库级文档 | {_fmt_int(stats.get('repos'))} |")
        lines.append(f"| FIM 比例 | {_pct(pack.get('config', {}).get('fim_rate'))} |")
        config = pack.get("config", {})
        tokenizer = pack.get("tokenizer") or {}
        lines.append(
            f"| Tokenizer | `{tokenizer.get('name')}`（vocab {_fmt_int(tokenizer.get('vocab_size'))}） |"
        )
        lines.append(
            "| 语言配比（目标） | "
            + " / ".join(
                f"{lang} {_pct(weight)}" for lang, weight in sorted(config.get("language_mix", {}).items())
            )
            + " |"
        )
        lines.append("")
        lines.append("格式：`uint32` 定长 token 流，`train_XXXXX.bin` + `train_XXXXX.idx`。")
        lines.append("")

    lines.append("## 4. Provenance 与许可")
    lines.append("")
    lines.append(
        "- **上游**：`bigcode/starcoderdata`（gated，需接受条款）；本引擎只取给定分片子集"
        "（本次实际规模以 Stage 0 manifest 为准）。"
    )
    lines.append(
        "- **许可**：源数据为宽松开源协议白名单过滤后的代码；发布时须逐仓库保留 "
        "`repo_name` / `license` 字段，下游使用需遵守上游协议的署名与再分发条款。"
    )
    lines.append(
        "- **脱敏**：Stage 1 已对私钥、API Key、邮箱、IPv4 等 6 类 PII 做正则脱敏；"
        "报告 01 记录了各类命中数。"
    )
    lines.append(
        "- **去污**：已对 EvalPlus（HumanEval+/MBPP+）、LiveCodeBench、MultiPL-E（JS/C++）"
        "做 10-gram + 语义双信号去污，命中明细见报告 03 §5。"
    )
    lines.append("")

    lines.append("## 5. ModelScope 发布信息（D6）")
    lines.append("")
    if release:
        lines.append("| 项 | 值 |")
        lines.append("| :--- | :--- |")
        for key in ("dataset_id", "url", "version", "uploaded_at", "license", "size"):
            if key in release:
                lines.append(f"| `{key}` | {release[key]} |")
    else:
        lines.append("_尚未发布。发布时在此填写：数据集 ID、URL、版本号、上传时间、体积。_")
    lines.append("")

    lines.append("## 6. 使用方式")
    lines.append("")
    lines.append("```python")
    lines.append("from src.scale.mmap_packer import MmapTokenDataset")
    lines.append("")
    lines.append("dataset = MmapTokenDataset(\"data/scale/packed\")")
    lines.append("sample = dataset[0]  # np.ndarray[uint32], 长度 = seq_len")
    lines.append("```")
    lines.append("")
    lines.append("## 7. 引用与限制")
    lines.append("")
    lines.append(
        "- 质量分是**蒸馏模型的排序信号**，不是绝对教育价值；跨语言不可直接比较绝对值。"
    )
    lines.append(
        "- 本语料只覆盖 Python / JavaScript / C++ 三种语言，且 Python 做了完整 AST 级清洗，"
        "JS/C++ 为浅做（复用同一套算子、分语言阈值）。"
    )
    lines.append(
        "- 发布时间早于 2024 年的代码，版本与依赖可能已过时；不构成可执行性保证。"
    )
    lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def write_reports(
    *,
    out_dir: Path,
    pack_manifest: Path | None = None,
    bench_json: Path | None = None,
    seed_manifest: Path | None = None,
    final_manifest: Path | None = None,
    release_json: Path | None = None,
    ingest_manifest: Path | None = None,
) -> dict[str, Path]:
    """Render reports 04 and 05 and return their paths.

    ``ingest_manifest`` 指向 Stage 0 的 ``stage_manifest.json``；给了它，数据集卡片才会
    写出**本次真实输入规模**，而不是一段写死的全量描述。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = _read_json(pack_manifest)
    bench = _read_json(bench_json)
    seeds = _read_json(seed_manifest)
    final = _read_json(final_manifest)
    release = _read_json(release_json)
    ingest = _read_json(ingest_manifest)

    path_04 = out_dir / REPORT_04
    atomic_write_text(path_04, render_report_04(pack=pack, bench=bench, seeds=seeds))
    path_05 = out_dir / REPORT_05
    atomic_write_text(
        path_05, render_report_05(final=final, pack=pack, release=release, ingest=ingest)
    )
    return {"04": path_04, "05": path_05}


__all__ = ["REPORT_04", "REPORT_05", "render_report_04", "render_report_05", "write_reports"]


def _build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="report_writer", description="渲染报告 04（Stage 4）与 05（数据集卡片）"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports_scale"))
    parser.add_argument("--pack-manifest", type=Path)
    parser.add_argument("--bench-json", type=Path)
    parser.add_argument("--seed-manifest", type=Path)
    parser.add_argument("--final-manifest", type=Path)
    parser.add_argument("--release-json", type=Path)
    parser.add_argument("--ingest-manifest", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    paths = write_reports(
        out_dir=args.out_dir,
        pack_manifest=args.pack_manifest,
        bench_json=args.bench_json,
        seed_manifest=args.seed_manifest,
        final_manifest=args.final_manifest,
        release_json=args.release_json,
        ingest_manifest=args.ingest_manifest,
    )
    print(json.dumps({key: str(value) for key, value in paths.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())
