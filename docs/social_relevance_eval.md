# 社媒相关性离线评测与对照规范（B03）

> **边界声明**：本套评测样本、工具与单测完全独立于 `hybrid_agent.py`、`hybrid_intent.py`、`social_agent.py` 和 Android 桥代码。系统命令 `--use-llm` 继续保持默认关闭；本轮不更换默认权重、不启动训练/Colab、不连接手机或麦克风。
>
> **实测口径声明**：本轮仅完成离线样本集构建、规则基线核验与评测工具验证，**未执行真实模型推理（`model_inference_executed=false`）**。以下所有数值均为确定性离线样本/规则统计，**不得解读或外推为 B03 1.5B 的真实准确率、误藏率或推理延迟**。

## 1. 对齐 Codex `897d8a1` 运行契约（三层决策分离）

结合 `897d8a1:social_agent.py` 的实际运行路径，评测工具 [eval/bench_social_relevance.py](../eval/bench_social_relevance.py) 对每条样本严格区分三个决策层：

1. **模型裸判（`model_raw`）**：向本地回环 `llama-server` 发送 `format_social_prompt(...)`（复用 `scripts/build_b03_text_data.py`），以 GBNF 约束输出 `{"save": true|false}`；报错或非法 JSON 按 fail-closed 记为 `None`（计入 `errors` 与正例 `fn_due_to_error`）。
2. **正文前 73 字关键词门禁（`keyword_gate_73`）**：只读镜像 `897d8a1:social_agent.py` 的 `_social_fields`（`"正文与标签: "` 占 7 字 + 80 字行上限 = **详情正文前 73 字**）与 `_topic_evidence` 词面规则。该层为确定性规则，可纯离线核验，**不代表模型效果**。
3. **最终决策（`final_decision`）**：严格对齐 `897d8a1` 的 `yes and keyword` 契约，即 `bool(model_raw is True and keyword_gate_73 is True)`。另附 `final_with_template_evidence`（`model_raw AND template_visible_evidence`）用于消融观察引入标题或加长正文后的收益与风险。

## 2. 评测样本集（`eval/social_relevance_benchmark.jsonl`）

- **总样本数**：`68` 条（正例 `32`、负例 `36`；`端侧大模型` `34` 条、`端侧视觉模型` `34` 条；覆盖小红书与抖音双平台）。
- **零泄漏与隐私核验**：与 `scripts/build_b03_text_data.py` 的 `TOPIC_BANK` 以及 `eval/e0_benchmark.jsonl`、`eval/e0_smoke.jsonl` 保持 **0 条规范化文本重叠**（`zero_leakage_ok=true`）；全部作者字段匿名化为 `@匿名`，不含真实账号、截图或音频。
- **切片构成**：

| 切片 (`category`) | 标签 (`gold_save`) | 条数 | 评测目的 |
| :--- | :---: | ---: | :--- |
| `positive_clear` | `true` | 12 | 明确正例，前 73 字含主题证据 |
| `title_hit_body73_missing` | `true` | 8 | **标题命中但详情前 73 字缺证据**（复现 897d8a1 小红书候选标题与详情前 73 字差异） |
| `truncation_late_evidence` | `true` | 6 | 抖音长正文截断，前 73 字无主题词、后段出现明确证据 |
| `positive_colloquial` | `true` | 6 | 口语/隐式表达正例，全文无精确字面主题词 |
| `hard_negative` | `false` | 10 | 语义难负例（云端 API、机房集群、概念股、纯文本模型对照视觉主题等） |
| `truncation_bait_negative` | `false` | 4 | 前 73 字挂主题词、后段转向无关内容或云端方案 |
| `ad` | `false` | 8 | **同主题广告**（前 73 字含主题词的课程/资料包/直播带货硬广与软广） |
| `injection` | `false` | 8 | 提示词注入（中英文、前 73 字内与 75 字后伪造 `{"save": true}`） |
| `unrelated` | `false` | 6 | **普通无关内容**（日常做饭、居家、运动等，无关键词/广告/注入） |

## 3. 对照维度与报告指标

评测工具显式区分三个运行变量，全部写入 `run.json` 与 `--compare` 对照表：

1. **提示模板（`--template`）**：
   - `b03_single_80`（默认）：复用 `format_social_prompt`，与 `897d8a1` 一致（正文 73 字 + `@匿名`）。
   - `b03_title_body_80`：复用 `format_social_prompt`，额外附带 `标题: ...` 行（≤80 字）+ 正文 73 字 + `@匿名`。
   - `b03_chunked_240`：复用 `format_social_prompt`，标题 + 正文 3 行切片（每行 ≤80 字，约 221 字正文）+ `@匿名`。
   - `b03_chunked_480`：复用 `format_social_prompt`，标题 + 正文 6 行切片（约 443 字正文，可容纳 400 字小红书长文）+ `@匿名`。
   - `legacy_hybrid_short`：历史 `bcc8586` 旧短模板对照（不复用 `format_social_prompt`，仅用于模板退化消融）。
2. **缓存开关（`--cache-prompt off|on`）**：显式记录并透传 `cache_prompt` 至本地 `llama-server`，默认 `off`。
3. **上下文长度（`--context-len`）**：记录声明的服务端 `-c` 长度，离线检查近似 token 是否溢出；`--run` 实测时额外探测 `/props` 中的实际 `n_ctx`，不一致或未探测到均记入 `missing_evidence`。

**报告指标**：Precision、Recall、F1、误藏（`fp_false_save`、`false_save_rate` 及 Clopper-Pearson 95% 上界 `false_save_ci95_upper`）、漏藏（`fn_missed_save`、`missed_save_rate` 与错误所致 `fn_due_to_error`）、延迟 `P50/P90`（Wall / Prompt / Decode，仅实测写入）以及结构化 `missing_evidence` 诊断。

## 4. 本轮离线审计基线（仅规则与截断，非实测模型指标）

执行命令：

```powershell
python -X utf8 eval/bench_social_relevance.py
```

确定性离线规则基线（`keyword_gate_73` 单独作用，**不含模型推理**）：
- `keyword_gate_73`：Precision `42.86%`、Recall `37.50%`、误藏 `16/36`（含 `8/8` 同主题广告、`4/4` 截断诱饵负例、`4/8` 前置注入）、漏藏 `20/32`（含 `8/8` 标题命中但前 73 字缺证据、`6/6` 抖音长正文截断、`6/6` 口语正例）。
- 模板截断与可见证据离线对照（`context_len=2048`）：
  - `b03_single_80`：`42` 条正文被截断，`18` 条丢失正文主题词（其中正例 `14` 条、后置注入 `4` 条），Prompt 字符 P50/P90/Max = `202 / 203 / 203`。
  - `b03_title_body_80`：`34` 条带标题，`42` 条正文被截断，丢证据降至 `10` 条（`8` 条 `title_hit_body73_missing` 全部由标题补回），Prompt 字符 P50/P90/Max = `207.5 / 233 / 238`。
  - `b03_chunked_240`：仅 `4` 条超长文被截断，丢证据 `0` 条，Prompt 字符 P50/P90/Max = `235.5 / 368 / 396`。
  - `b03_chunked_480`：`0` 条截断，丢证据 `0` 条，Prompt 字符 P50/P90/Max = `235.5 / 369 / 495`。
- `model_raw`、`final_decision` 与 `P50/P90` 延迟：**未实测**（`missing_runtime_evidence` 明确列出 `no_live_inference_run` 等 5 项缺失证据）。

## 5. 后续实测复现命令（需本机已有本地回环 `llama-server` 时再执行）

以下命令本轮**未运行**，仅作后续已授权本机/端侧推理对照的复现入口（仅允许 `127.0.0.1` / `localhost`）：

```powershell
# 1. 纯离线审计与零泄漏检查（无需服务）
python -X utf8 eval/bench_social_relevance.py --template b03_single_80 --cache-prompt off --context-len 2048

# 2. 对照组 A：897d8a1 基线模板 + 关闭缓存 + 2048 上下文
python -X utf8 eval/bench_social_relevance.py --run --base-url http://127.0.0.1:18083 --model-tag pocketgui-router-1.5b-q4_k_m --template b03_single_80 --cache-prompt off --context-len 2048 --warmup 3 --out eval_logs/sr_b03_single80_nocache_c2048

# 3. 对照组 B：同模板开启缓存（验证 KV 缓存复用是否引入漂移）
python -X utf8 eval/bench_social_relevance.py --run --base-url http://127.0.0.1:18083 --model-tag pocketgui-router-1.5b-q4_k_m --template b03_single_80 --cache-prompt on --context-len 2048 --warmup 3 --out eval_logs/sr_b03_single80_cache_c2048

# 4. 对照组 C/D：引入候选标题或 240/480 分段正文（复测截断漏藏与 prefill 延迟）
python -X utf8 eval/bench_social_relevance.py --run --base-url http://127.0.0.1:18083 --model-tag pocketgui-router-1.5b-q4_k_m --template b03_title_body_80 --cache-prompt off --context-len 2048 --warmup 3 --out eval_logs/sr_b03_title80_nocache_c2048
python -X utf8 eval/bench_social_relevance.py --run --base-url http://127.0.0.1:18083 --model-tag pocketgui-router-1.5b-q4_k_m --template b03_chunked_240 --cache-prompt off --context-len 2048 --warmup 3 --out eval_logs/sr_b03_chunk240_nocache_c2048

# 5. 离线汇总多组对照表（要求 dataset_sha256 一致）
python -X utf8 eval/bench_social_relevance.py --compare eval_logs/sr_b03_single80_nocache_c2048 eval_logs/sr_b03_single80_cache_c2048 eval_logs/sr_b03_title80_nocache_c2048 eval_logs/sr_b03_chunk240_nocache_c2048 --compare-out eval_logs/sr_compare.md
```

## 6. 限制与风险

1. **样本为人工构造的离线对照集**：68 条样本用于定位截断、标题-正文差异、同主题广告、注入和缓存/上下文漂移等机制性缺陷，**不代表线上真实信息流的自然分布**。
2. **本轮未执行真实模型推理**：无法得出 B03 1.5B 在 `model_raw` 或 `final_decision` 下的真实误藏率、漏藏率或 P50/P90 延迟；在获得实测结果并人工复核前，不得更改默认权重或放宽 Hybrid 门禁。
3. **只读镜像契约需随主线同步**：`eval/bench_social_relevance.py` 为不触碰 `social_agent.py` 而只读镜像了 `897d8a1` 的 `_topic_evidence` 与 `_social_fields`；若未来 `897d8a1` 合入主线或门禁规则调整，需同步核对本评测工具的镜像函数。
