"""Self-contained HTML report and atomic UTF-8 output."""
import html
import os
from pathlib import Path
import tempfile


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as stream:
            name = stream.name
            stream.write(text)
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def render_report(data):
    def esc(value):
        return html.escape(str(value), quote=True)
    docs = data.get('documents', [])
    chunks = data.get('chunks', [])
    issues = data.get('issues', [])
    stats = data.get('stats', {})
    counts = stats.get('issue_counts', {}).get('severity', {})
    ev = data.get('eval')
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG 诊断报告</title>', '''<style>body{font:15px/1.6 system-ui,sans-serif;background:#f4f6fa;color:#17243b;margin:0}main{max-width:1200px;margin:auto;padding:24px}h1,h2{color:#173b70}.grid{display:flex;flex-wrap:wrap;gap:12px}.card,section{background:white;border:1px solid #dce4ef;border-radius:10px;padding:14px;margin:12px 0}.metric{min-width:120px;flex:1}.metric b{display:block;font-size:21px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.a{background:#dcecff}.b{background:#e0f4e8}.overlap{background:#ffd99b;text-decoration:underline}.structural{outline:2px dotted #c44}.badge{background:#ffe6d8;padding:2px 6px;border-radius:5px;margin:2px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;text-align:left;padding:8px;overflow-wrap:anywhere}select{padding:8px;max-width:100%}.muted{color:#62718a}</style><main><h1>RAG 诊断报告</h1><div class="grid">''']
    metrics = [('文档数', len(docs)), ('总块数', len(chunks)), ('字符 min / p50 / p90 / max', ' / '.join(str(stats.get(k, 0)) for k in ('char_min','char_p50','char_p90','char_max'))), ('估算 Token', stats.get('token_total', 0)), ('Error / Warn', f"{counts.get('error', 0)} / {counts.get('warn', 0)}")]
    if ev is not None:
        k = ev.get('k', 0)
        metrics += [(f'Hit@{k}', ev.get('hit_rate_at_k', 0)), (f'Mean Recall@{k}', ev.get('mean_recall_at_k', 0)), (f'MRR@{k}', ev.get('mrr_at_k', 0))]
    for label, value in metrics:
        out.append(f'<div class="card metric">{esc(label)}<b>{esc(value)}</b></div>')
    out.append('</div><section><h2>文档切分体检</h2>')
    if docs:
        out.append('<label>选择文档 <select id="doc-select">')
        for i, d in enumerate(docs): out.append(f'<option value="{i}">{esc(d["doc_id"])}</option>')
        out.append('</select></label>')
        for i, d in enumerate(docs):
            relevant = [c for c in chunks if c['doc_id'] == d['doc_id']]
            out.append(f'<div class="document" data-index="{i}"'+ (' hidden' if i else '') + '><h3>原文切分高亮</h3><pre>')
            text = d['text']; boundaries = {0, len(text)}
            for c in relevant:
                boundaries.update((max(0, min(len(text), c['start_offset'])), max(0, min(len(text), c['end_offset']))))
            points = sorted(boundaries)
            for start, end in zip(points, points[1:]):
                active = [(j,c) for j,c in enumerate(relevant) if c['start_offset'] <= start and c['end_offset'] >= end]
                if active:
                    j,c = active[-1]; overlap = j > 0 and start < relevant[j-1]['end_offset']
                    marks = ', '.join(x['rule'] for x in issues if x.get('doc_id') == d['doc_id'] and x.get('chunk_id') == c['chunk_id'])
                    structural = ' structural' if any(x in marks for x in ('broken_code_fence', 'broken_table', 'orphan_heading', 'offset_mismatch')) else ''
                    out.append(f'<span class="{"overlap" if overlap else ("a" if j % 2 == 0 else "b")}{structural}" title="{esc(c["chunk_id"])} {esc(marks)}">{esc(text[start:end])}</span>')
                else: out.append(esc(text[start:end]))
            out.append('</pre><h3>块明细</h3>')
            if not relevant: out.append('<p class="muted">没有切分块</p>')
            for c in relevant:
                badges = ' '.join(f'<span class="badge">{esc(x["severity"])}: {esc(x["rule"])}</span>' for x in issues if x.get('chunk_id') == c['chunk_id'] and x.get('doc_id') == c['doc_id'])
                out.append(f'<div class="card"><b>{esc(c["chunk_id"])}</b> · {esc(" / ".join(c.get("heading_path", [])))}<br>字符 {esc(c["char_len"])} · Token {esc(c["est_tokens"])} · 重叠 {esc(c.get("meta", {}).get("overlap_chars", 0))} {badges}<pre>{esc(c["text"])}</pre></div>')
            out.append('</div>')
    else: out.append('<p class="muted">没有文档</p>')
    out.append('</section><section><h2>体检告警汇总</h2>')
    if issues:
        out.append('<table><thead><tr><th>级别</th><th>规则</th><th>文档</th><th>块 ID</th><th>说明</th></tr></thead><tbody>')
        for issue in issues: out.append('<tr>' + ''.join(f'<td>{esc(issue.get(k, ""))}</td>' for k in ('severity','rule','doc_id','chunk_id','message')) + '</tr>')
        out.append('</tbody></table>')
    else: out.append('<p class="muted">没有告警</p>')
    out.append('</section>')
    if ev is not None:
        out.append('<section><h2>检索评测明细</h2>')
        lookup = {c['chunk_id']: c for c in chunks}
        for result in ev.get('results', []):
            out.append(f'<div class="card"><b>{esc(result["query_id"])}</b> {esc(result["query"])}<p>Hit: {esc(result["hit_at_k"])} · Recall: {esc(result["recall_at_k"])} · MRR: {esc(result["mrr_at_k"])}</p><p>命中目标: {esc(", ".join(result["matched_targets"]))}<br>漏召目标: {esc(", ".join(result["missed_targets"]))}</p>')
            for hit in result['hits']:
                out.append(f'<p>#{esc(hit["rank"])} {esc(hit["chunk_id"])} · 分数 {esc(hit["score"])}<br>{esc(lookup.get(hit["chunk_id"], {}).get("text", "")[:240])}</p>')
            out.append('</div>')
        if not ev.get('results'): out.append('<p class="muted">没有评测结果</p>')
        out.append('</section>')
    out.append('''</main><script>const s=document.getElementById('doc-select');if(s)s.addEventListener('change',()=>document.querySelectorAll('.document').forEach(d=>d.hidden=d.dataset.index!==s.value));</script></html>''')
    return ''.join(out)
