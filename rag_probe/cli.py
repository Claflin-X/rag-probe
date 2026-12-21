import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import zipapp
import shutil
from .config import assemble_config, strict_json, positive
from .html_report import atomic_write, render_report, render_compare_html
from .diff import compare_eval_files
from .exporter import export_eval_file
from .loaders import load_document, TextLoader, MarkdownLoader, HtmlLoader, DocxLoader
from .linter import lint_chunks
from .models import ConfigError, EvalCase
from .retrieval import evaluate_retrieval


def cases_from_file(path):
    cases = []
    allowed = {'query_id','query','expected_doc_ids','expected_chunk_ids','expected_substrings'}
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = strict_json(line)
            if not isinstance(obj, dict) or set(obj) - allowed:
                raise ValueError('unknown fields or non-object')
            if not all(isinstance(obj.get(k), str) and obj[k].strip() for k in ('query_id', 'query')):
                raise ValueError('query_id and query must be nonempty strings')
            for key in ('expected_doc_ids','expected_chunk_ids','expected_substrings'):
                value = obj.get(key, [])
                if not isinstance(value, list) or not all(isinstance(x, str) and x for x in value):
                    raise ValueError(f'{key} must be a list of nonempty strings')
            cases.append(EvalCase(**obj))
        except Exception as exc:
            raise ConfigError(f'Invalid case at line {number}: {exc}') from exc
    if not cases:
        raise ConfigError('Evaluation cases are empty')
    if len({c.query_id for c in cases}) != len(cases):
        raise ConfigError('Duplicate query_id')
    return cases


def diagnose(input_path, config):
    root = Path(input_path)
    if root.is_file():
        paths = [root]; directory = False
    elif root.is_dir():
        extensions = {e.lower() for loader in [TextLoader(), MarkdownLoader(), HtmlLoader(), DocxLoader(), *config['loaders']] for e in loader.extensions}
        paths = sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in extensions), key=lambda p: p.relative_to(root).as_posix())
        directory = True
    else:
        raise ConfigError(f'Input does not exist: {root}')
    if not paths:
        raise ConfigError('No supported documents found')
    docs, chunks, issues = [], [], []
    for path in paths:
        doc = load_document(path, loaders=config['loaders'], doc_id=path.relative_to(root).as_posix() if directory else path.stem)
        parts = config['splitter'].split(doc)
        lint = lint_chunks(doc, parts, **config['lint'])
        docs.append(doc); chunks.extend(parts); issues.extend(lint['issues'])
    lengths = sorted(c.char_len for c in chunks)
    def percentile(p): return lengths[math.ceil(p*len(lengths))-1] if lengths else 0
    severity, rules = {}, {}
    for issue in issues:
        severity[issue.severity] = severity.get(issue.severity, 0) + 1
        rules[issue.rule] = rules.get(issue.rule, 0) + 1
    return {'documents': [d.to_dict() for d in docs], 'chunks': [c.to_dict() for c in chunks], 'issues': [i.to_dict() for i in issues], 'stats': {'chunk_count': len(chunks), 'char_min': min(lengths, default=0), 'char_p50': percentile(.5), 'char_p90': percentile(.9), 'char_max': max(lengths, default=0), 'token_total': sum(c.est_tokens for c in chunks), 'issue_counts': {'severity': severity, 'rule': rules}}}, chunks


def init_demo(directory, force):
    files = {
        'rag-probe.config.json': '{\n  "splitter": {"type": "builtin:markdown", "options": {"chunk_size": 500}},\n  "eval": {"top_k": 5}\n}\n',
        'docs/sample.md': '# 项目指南\n\n这是一个离线 RAG 诊断示例，介绍切分与检索。\n\n## 配置\n\n| 参数 | 说明 |\n| --- | --- |\n| top_k | 检索数量 |\n\n### 示例代码\n\n```python\nprint("你好，RAG")\n```\n',
        'eval_cases.jsonl': '{"query_id":"q1","query":"检索数量","expected_doc_ids":["sample.md"],"expected_substrings":["检索数量"]}\n',
        'plugins/sample_splitter.py': 'from rag_probe.models import BaseSplitter\nfrom rag_probe.splitters import MarkdownSplitter\n\nclass SampleSplitter(BaseSplitter):\n    def split(self, doc):\n        return MarkdownSplitter(self.options).split(doc)\n',
    }
    root = Path(directory)
    existing = [root / f for f in files if (root / f).exists()]
    if existing and not force:
        raise ConfigError(f'Files already exist: {existing[0]} (use --force)')
    for name, content in files.items(): atomic_write(root / name, content)
    print(f'示例已生成: {root}')


def pack(out):
    # Source files are also available from within a running zipapp.
    import importlib.resources as resources
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / 'src'; root.mkdir(); package = root / 'rag_probe'; package.mkdir()
        for entry in resources.files('rag_probe').iterdir():
            if entry.name.endswith('.py') and entry.is_file():
                (package / entry.name).write_bytes(entry.read_bytes())
        (root / '__main__.py').write_text('from rag_probe.cli import main\nraise SystemExit(main())\n', encoding='utf-8')
        target = Path(out).resolve(); target.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tmp) / 'package.pyz'
        zipapp.create_archive(root, target=temporary, filter=lambda p: p != temporary)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
            atomic = Path(stream.name)
        try:
            shutil.copyfile(temporary, atomic)
            atomic.replace(target)
        finally:
            if atomic.exists(): atomic.unlink()
    print(f'已打包: {target}')


def write_outputs(outputs):
    # Hard-link staged files into place: link fails atomically if a target exists.
    staged, committed = [], []
    try:
        paths = [Path(target).resolve() for target, _ in outputs]
        if len(set(paths)) != len(paths):
            raise ConfigError('Output paths must differ')
        for path, (_, content) in zip(paths, outputs):
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise ConfigError(f'Output already exists: {path}')
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as f:
                staged.append((path, Path(f.name)))
                f.write(content)
        for path, tmp in staged:
            os.link(tmp, path)
            committed.append(path)
    except Exception:
        for path in reversed(committed):
            path.unlink(missing_ok=True)
        raise
    finally:
        for _, tmp in staged:
            tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='rag-probe')
    subs = parser.add_subparsers(dest='command', required=True)
    init = subs.add_parser('init'); init.add_argument('--dir', default='.'); init.add_argument('--force', action='store_true')
    for name in ('inspect', 'eval'):
        p = subs.add_parser(name); p.add_argument('--input', required=True); p.add_argument('--config'); p.add_argument('--out-json'); p.add_argument('--out-html')
        if name == 'eval': p.add_argument('--cases', required=True); p.add_argument('--top-k', type=int)
    p = subs.add_parser('compare'); p.add_argument('--base', required=True); p.add_argument('--cand', required=True); p.add_argument('--out-json'); p.add_argument('--out-html')
    p = subs.add_parser('export'); p.add_argument('--input', required=True); p.add_argument('--out', required=True); p.add_argument('--id-field', choices=('doc', 'chunk'), default='doc')
    p = subs.add_parser('pack'); p.add_argument('--out', default='dist/rag-probe.pyz')
    args = parser.parse_args(argv)
    try:
        if args.command == 'init': init_demo(args.dir, args.force); return 0
        if args.command == 'pack': pack(args.out); return 0
        if args.command == 'compare':
            diff = compare_eval_files(args.base, args.cand)
            outputs = []
            if args.out_json: outputs.append((args.out_json, json.dumps(diff, ensure_ascii=False, indent=2, allow_nan=False) + '\n'))
            if args.out_html: outputs.append((args.out_html, render_compare_html(diff)))
            write_outputs(outputs)
            print(f"退化 {len(diff['regressed'])} · 提升 {len(diff['improved'])} · k_mismatch {diff['k_mismatch']}")
            return 0
        if args.command == 'export':
            target = Path(args.out).resolve()
            if target.exists(): raise ConfigError(f'Output already exists: {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp) / 'traces.jsonl'
                count = export_eval_file(args.input, staged, id_field=args.id_field)
                os.link(staged, target)
            print(f'已导出 {count} 条轨迹')
            return 0
        if args.out_json and args.out_html and Path(args.out_json).resolve() == Path(args.out_html).resolve(): raise ConfigError('Output paths must differ')
        config = assemble_config(args.config, include_retriever=args.command != 'inspect')
        top_k = positive(args.top_k, 'top_k') if args.command == 'eval' and args.top_k is not None else config['top_k']
        cases = cases_from_file(args.cases) if args.command == 'eval' else None
        data, chunks = diagnose(args.input, config)
        if cases is not None: data['eval'] = evaluate_retrieval(config['retriever'], chunks, cases, top_k=top_k).to_dict()
        serialized = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
        report = render_report(data) if args.out_html else None
        outputs = []
        if args.out_json: outputs.append((args.out_json, serialized))
        if args.out_html: outputs.append((args.out_html, report))
        write_outputs(outputs)
        print(f"文档 {len(data['documents'])} · 块 {len(chunks)} · 告警 {len(data['issues'])}")
        if cases is not None: print(f"Hit@{top_k}: {data['eval']['hit_rate_at_k']:.3f} · Recall: {data['eval']['mean_recall_at_k']:.3f} · MRR: {data['eval']['mrr_at_k']:.3f}")
        return 0
    except (Exception, SystemExit) as exc:
        print(f'错误: {exc}', file=sys.stderr)
        return 2
