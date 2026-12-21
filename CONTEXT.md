# rag-probe v0.2.0
纯 Python 3.10+ 标准库；本机验证 Python 3.13.14，零第三方依赖。
入口：`python -m rag_probe` 或 `python dist/rag-probe.pyz`。
- `init --dir PATH [--force]` 生成演示资料。
- `inspect --input PATH [--config FILE] [--out-json FILE] [--out-html FILE]` 切分与体检，不构造检索器。
- `eval --input PATH --cases JSONL [--config FILE] [--top-k K] [--out-json FILE] [--out-html FILE]` 检索评测。
- `compare --base BASE.json --cand CAND.json [--out-json FILE] [--out-html FILE]` 对比评测报告。
- `export --input EVAL.json --out TRACES.jsonl [--id-field doc|chunk]` 导出 agent-gate 轨迹。
- `pack [--out FILE]` 构建 zipapp；报告及轨迹输出不会覆盖已有文件。
配置为严格 JSON；可选 loaders、tokenizer、splitter、retriever、lint、eval；插件路径相对配置文件。
插件按 `{"type":"plugin","path":"file.py:Class","options":{}}` 配置，四类插件在当前进程执行，仅加载可信代码。
默认 CJK bigram、Markdown 切分和 BM25；目录文档 ID 为相对路径，偏移基于提取后文本的 Python 字符。
评测目标支持 doc:、chunk:、substring:；HTML 自包含，含指标说明和 A/B 对比。
`builtin:http_embedding` 配置 url、model，可设 headers 环境变量、timeout_s、batch_size、include_heading_path、cache_path；仅向可信地址发送文本。
`builtin:rrf` 配置 retrievers、rrf_k、candidate_k；子检索器支持 BM25、HTTP 和插件，可设置 weight。
缓存按模型与文本哈希区分；切换同名模型服务时使用不同缓存文件。
比较的 delta 为 cand - base；不同 K 或查询集会提示，单侧缺失值为 null。
测试：设置 `RAG_PROBE_VERIFY_DIST=1` 后执行 `python -m unittest discover -s tests -v`；普通测试仅构建临时包。
dist/rag-probe.pyz SHA-256: 94dd47416ee2a3607f50a8dc84bf7ebbba11aae6fa8c93bb0204ac37edb22657。
未验证：Python 3.10、真实服务和 TLS、真实业务语料、跨进程缓存并写、agent-gate 实机和浏览器视觉验收。
