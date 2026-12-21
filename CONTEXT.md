# rag-probe · v0.1
纯 Python 3.10+ 标准库；本机验证 Python 3.13.14，未验证其他版本及真实业务语料。
运行：`python -m rag_probe` 或 `python dist/rag-probe.pyz`。
- `init --dir PATH [--force]` 生成演示配置、文档、评测集和外部切分插件；默认不覆盖。
- `inspect --input FILE_OR_DIR [--config FILE] [--out-json FILE] [--out-html FILE]` 加载、切分和体检。
- `eval --input FILE_OR_DIR --cases FILE [--config FILE] [--top-k K] [--out-json FILE] [--out-html FILE]` 增加检索评测。
- `pack [--out FILE]` 构建标准库 zipapp，默认 dist/rag-probe.pyz。
配置为严格 JSON；可选 loaders、tokenizer、splitter、retriever、lint 和 eval；插件相对路径以配置文件目录解析。
四类插件按 `{"type":"plugin","path":"file.py:Class","options":{}}` 配置；loaders 是列表，其余是对象。
仅加载可信插件：插件在当前进程运行并拥有相同权限。插件分别继承 BaseLoader、BaseTokenizer、BaseSplitter、BaseRetriever，构造接收 options。
默认 CJK bigram、Markdown 切分和 BM25；内置切分器及 BM25 使用配置的 tokenizer。
目录文档 ID 为相对路径，单文件 ID 为主名；偏移基于归一化后的提取文本，单位是 Python 字符。
评测目标分别以 doc:、chunk:、substring: 区分；指标和切分契约见现有源码及测试。
HTML 自包含且转义文档内容；JSON 与 HTML 先准备临时文件并替换，失败时尝试恢复已有输出。
验证：`python -m unittest discover -s tests -v`；含四类磁盘插件的源码/zipapp 隔离比较。尚未发布。
HTTP Embedding、RRF、A/B Diff、agent-gate exporter 不属于 v0.1。
