# rag-probe (v0.2.0)

[![Python CI](https://github.com/Claflin-X/rag-probe/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/Claflin-X/rag-probe/actions/workflows/ci.yml)

零第三方依赖、纯 Python 3.10+ 标准库实现的 RAG 文档切分体检、混合检索评测、A/B 策略对比与离线单文件 HTML 诊断工具。支持 4 类外部 `.py` 插件热挂载、一键导出 `agent-gate` 标准轨迹及单文件 `.pyz` 离线分发。

## 30 秒演示 · 为什么退款政策从首位消失了？

同一个查询，加入一份带测试标记的文档后，Top 1 从 `policy.md` 变为 `note.md`，目标文档 Hit@1 从 1 降到 0。示例追踪已知污染样本，未做通用注入识别。

![为什么退款政策从首位消失了？](examples/security_demo/comparison.gif)

```bash
python -I -S -B examples/security_demo/run_demo.py
```

仅用标准库，模拟 Agent 和订单，无真实模型或交易。[查看架构图、三仓联调与验收结果](examples/security_demo/README.md)

## 核心特性

- **零依赖单文件交付**：仅使用 Python 3.10+ 标准库，可打包为 `dist/rag-probe.pyz` 直接拷入离线环境运行，且打包后依然支持加载宿主机磁盘上的 4 类外部 `.py` 插件。
- **开箱即用多格式加载**：内置 `.txt`、`.md`、`.html` 及纯标准库 `.docx` 解析（按 ZIP 全包解压总量 20 MiB 限流防炸），统一 LF 换行并严守原文字符偏移不变量。
- **切分策略与结构体检（Lint）**：内置 `fixed`、`recursive`、`markdown`（代码块与表格原子保护）三套切分器；自动检测断代码块、断表格、孤儿标题、偏移错位、超短/超长块与重复块。
- **离线 BM25 + HTTP Embedding + RRF 混合检索**：
  - `builtin:bm25`：内置 `cjk_bigram` 分词与确定性排序，默认融合标题层级；
  - `builtin:http_embedding`：纯标准库 `http.client` 对接任意 OpenAI 兼容 `/v1/embeddings`（显式禁止跟随 3xx 重定向），支持 `${ENV_VAR}` 密钥展开与本地 JSONL 向量缓存省费提速；
  - `builtin:rrf`：支持将内置检索器与外部插件按权重做 Reciprocal Rank Fusion 融合。
- **A/B 策略 Diff 与升级版单文件 HTML 报告**：零外部 CDN/字体，自带宽屏左右分栏原文高亮、三层指标说明（`?` 气泡 + 口径折叠栏 + 中文告警短标签）以及基线 vs 候选 A/B 退化/提升对照页。
- **无缝对接 `agent-gate`**：通过 `export` 按 `doc`（默认）或 `chunk` 粒度导出 `agent-gate` 标准轨迹，打通“RAG 评测 → CI 确定性门禁”闭环。

---

## 快速上手

以下命令使用源码入口 `python -m rag_probe`；除 `pack` 外，均可直接替换为 `python dist/rag-probe.pyz`。

```bash
# 1. 生成最小演示项目（默认不覆盖已有文件，加 --force 允许覆盖）
python -m rag_probe init --dir demo

# 2. 切分与结构体检（不构造检索器，不强求 Embedding 环境变量）
python -m rag_probe inspect \
  --input demo/docs \
  --config demo/rag-probe.config.json \
  --out-json demo/inspect.json \
  --out-html demo/inspect.html

# 3. 执行切分体检 + 检索召回评测
python -m rag_probe eval \
  --input demo/docs \
  --cases demo/eval_cases.jsonl \
  --config demo/rag-probe.config.json \
  --top-k 5 \
  --out-json demo/eval.json \
  --out-html demo/report.html

# 4. 对比两套策略的 eval 报告（输出指标差值、Bad Case 分组与 A/B HTML）
python -m rag_probe compare \
  --base demo/eval_fixed.json \
  --cand demo/eval_md.json \
  --out-json demo/diff.json \
  --out-html demo/compare.html

# 5. 导出为 agent-gate 标准轨迹（默认按去重 doc_id，可选 --id-field chunk）
python -m rag_probe export \
  --input demo/eval.json \
  --out demo/traces.jsonl \
  --id-field doc

# 6. 构建纯净单文件发布包
python -m rag_probe pack --out dist/rag-probe.pyz
```

## 混合检索与外部插件配置示例

配置文件为严格 JSON；所有外部插件的相对 path 与 cache_path 均以配置文件所在目录为基准解析。

```json
{
  "loaders": [
    {
      "type": "plugin",
      "path": "plugins/custom_loader.py:CustomLoader",
      "options": {}
    }
  ],
  "tokenizer": {
    "type": "builtin:cjk_bigram",
    "options": {}
  },
  "splitter": {
    "type": "builtin:markdown",
    "options": {
      "chunk_size": 500,
      "chunk_overlap": 50,
      "protect_code_blocks": true,
      "protect_tables": true
    }
  },
  "retriever": {
    "type": "builtin:rrf",
    "options": {
      "rrf_k": 60,
      "candidate_k": 20,
      "retrievers": [
        {
          "type": "builtin:bm25",
          "weight": 1.0,
          "options": {
            "include_heading_path": true
          }
        },
        {
          "type": "builtin:http_embedding",
          "weight": 1.2,
          "options": {
            "url": "http://127.0.0.1:11434/v1/embeddings",
            "model": "bge-m3",
            "headers": {
              "Authorization": "Bearer ${EMBED_API_KEY}"
            },
            "cache_path": "cache/embeddings.jsonl",
            "batch_size": 32,
            "timeout_s": 30
          }
        }
      ]
    }
  },
  "lint": {
    "min_chars": 40,
    "max_chars": 1200
  },
  "eval": {
    "top_k": 5
  }
}
```

运行 inspect 时不会装配检索器，也不要求设置 `${EMBED_API_KEY}`；运行 eval 且启用 http_embedding 时缺失或为空会返回退出码 2，且严禁将展开后的密钥写入报错、日志或缓存。向量缓存按 (model, sha256(text)) 区分；切换同名模型服务时请指定不同的 cache_path。

## 安全边界与注意事项

仅加载可信本地插件与可信地址：4 类外部 .py 插件在当前进程执行，无进程级沙箱；启用 http_embedding 会向配置地址发送文本块与查询，仅面向可信服务使用（默认拒绝 3xx 重定向）。文档与评测口径：目录扫描以相对根目录的 POSIX 路径作为 doc_id，单文件以主名作为 doc_id；评测目标按 doc:、chunk:、substring: 区分；PDF 解析建议经外部工具转 Markdown 或通过 BaseLoader 插件接入。验证范围：已在 Windows Python 3.13.14 通过全量 52 项单元测试、四类包外插件 .pyz 隔离验收及单文件 HTML 浏览器验证；Python 3.10、真实远程 Embedding 服务/TLS、跨进程缓存并发写及大规模真实业务语料尚未实机验证。

## 自检测试

```bash
# 仅跑临时打包隔离测试（不触碰 dist/）
python -m unittest discover -s tests -v

# 同时直接校验已有发布包 dist/rag-probe.pyz
set RAG_PROBE_VERIFY_DIST=1
python -m unittest discover -s tests -v
```
---

## 零依赖 AI 工程三件套

本工具属于纯 Python 3.10+ 标准库、零第三方依赖、单文件 `.pyz` 离线交付的 AI 工程质量工具集，三者通过标准 `traces.jsonl` 轨迹契约无缝衔接：

| 工具 | 核心定位 | 上下游联动 |
| :--- | :--- | :--- |
| **[rag-probe](https://github.com/Claflin-X/rag-probe)** | RAG 文档切分体检、混合检索与 A/B 诊断 | 上游：`export` 导出检索轨迹（`retrieved_ids`、`output`、`post_state`）喂给 `agent-gate` |
| **[mcp-guard](https://github.com/Claflin-X/mcp-guard)** | MCP stdio/HTTP 代理、策略拦截与离线回放 | 上游：`export` 导出工具调用轨迹（`tool_calls`）喂给 `agent-gate` |
| **[agent-gate](https://github.com/Claflin-X/agent-gate)** | 黑盒 Agent 回归评测、离线审计与基线 Diff 门禁 | 下游：统一消费上游 `traces.jsonl`，在 CI 中执行确定性质量卡点 |

### 端到端联调示例

**1. RAG 检索评测 -> `agent-gate` 质量门禁（已完成 `.pyz` 实机联调）**

```bash
python rag-probe.pyz eval --input docs --cases eval_cases.jsonl --out-json eval.json --out-html report.html
python rag-probe.pyz export --input eval.json --out rag_traces.jsonl
python agent-gate.pyz audit --config gate_config.json --cases gate_cases --traces rag_traces.jsonl --save-baseline base.json
```

**2. MCP 调用录制 -> `agent-gate` 红线审计**

```bash
python mcp-guard.pyz export --input mcp_record.jsonl --out mcp_traces.jsonl --case-id mcp_case_001
python agent-gate.pyz audit --config gate_config.json --cases gate_cases --traces mcp_traces.jsonl
```
