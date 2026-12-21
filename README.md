# rag-probe (v0.1.0)

零第三方依赖、纯 Python 3.10+ 标准库实现的 RAG 文档切分体检、离线 BM25 检索评测与单文件 HTML 诊断报告工具。支持 4 类外部 `.py` 插件热挂载及单文件 `.pyz` 离线分发。

## 核心特性

- **零依赖单文件交付**：仅使用 Python 3.10+ 标准库，可打包为 `dist/rag-probe.pyz` 直接拷入离线环境运行，且打包后依然支持加载宿主机磁盘上的 4 类外部 `.py` 插件。
- **开箱即用多格式加载**：内置 `.txt`、`.md`、`.html` 及纯标准库 `.docx` 解析（默认按 ZIP 解压总量 20 MiB 限流防炸），统一 LF 换行并保留精确原文字符偏移。
- **切分策略与结构体检（Lint）**：内置 `fixed`、`recursive`、`markdown`（支持代码块与表格原子保护）三套切分器；自动检测断代码块、断表格、孤儿标题、偏移错位、超短/超长块与重复块。
- **中文友好离线 BM25 评测**：内置 `cjk_bigram` 分词与确定性 BM25，支持按 `doc:`、`chunk:`、`substring:` 三种目标口径评估 `Hit@K`、`Mean Recall@K` 与 `MRR@K`。
- **零外链单文件 HTML 报告**：输出自包含离线 HTML 诊断报告（严格转义防 XSS，原子替换写盘失败不覆盖旧文件），直观查看原文切分边界、告警与召回明细。

---

## 快速上手

以下命令使用源码入口 `python -m rag_probe`；除 `pack` 外，均可直接替换为 `python dist/rag-probe.pyz`。

```bash
# 1. 生成最小演示项目（默认不覆盖已有文件，加 --force 允许覆盖）
python -m rag_probe init --dir demo

# 2. 对单文件或目录执行切分体检，并生成 JSON / 单文件 HTML 报告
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

# 4. 构建纯净单文件发布包
python -m rag_probe pack --out dist/rag-probe.pyz
```

## 配置与插件扩展

配置文件为严格 JSON，所有字段均可选；外部插件的相对 `path` 一律以配置文件所在目录为基准解析。

- `loaders`：数组，追加或覆盖文档加载器（继承 `rag_probe.models.BaseLoader`）。
- `tokenizer`：对象，默认 `builtin:cjk_bigram`（自定义插件继承 `BaseTokenizer`）。
- `splitter`：对象，支持 `builtin:fixed` / `builtin:recursive` / `builtin:markdown` 或插件（继承 `BaseSplitter`）。
- `retriever`：对象，默认 `builtin:bm25`（自定义插件继承 `BaseRetriever`）。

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
    "type": "builtin:bm25",
    "options": {
      "include_heading_path": true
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

## 边界与注意事项

- **仅加载可信本地插件**：外部 `.py` 插件在当前进程执行，拥有与主进程相同的权限，无进程级沙箱。
- **文档 ID 约定**：单文件输入默认以文件主名为 `doc_id`，目录扫描统一使用相对根目录的 POSIX 路径作为唯一 `doc_id`。
- **PDF 与向量检索定位**：内核不内置 PDF 二进制解析与本地模型推理；PDF 建议经由外部工具转 Markdown 或通过 `BaseLoader` 插件接入；HTTP Embedding、RRF 混合检索、A/B 策略 Diff 与 `agent-gate` 导出规划在 v0.2。
- **当前验证范围**：已在 Windows Python 3.13.14 通过全量 26 项单元测试与四类包外插件 `.pyz` 隔离验收；其他 Python 版本与真实大规模业务语料尚未实机验证。

## 自检测试

```bash
python -m unittest discover -s tests -v
```
