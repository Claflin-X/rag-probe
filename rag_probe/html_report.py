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


LABELS = {'broken_code_fence':'代码块截断', 'broken_table':'表格截断', 'orphan_heading':'孤儿标题', 'offset_mismatch':'偏移错位', 'tiny_chunk':'超短碎片', 'oversized_chunk':'超长块', 'duplicate_chunk':'重复块'}


def rule_label(rule):
    return rule + ' · ' + LABELS[rule] if rule in LABELS else rule


def tip(text):
    return '<span class="tip" tabindex="0">?<span class="bubble">' + html.escape(text) + '</span></span>'


def reference():
    return '<details class="reference"><summary>指标口径与排查参考</summary><p>切分层：块数为全部文档的总块数，字符 min / p50 / p90 / max 使用全局最近秩，Token 为估算值。</p><p>体检层：Error 是优先排查的结构硬伤，Warn 是分布告警；按规则触发次数统计。</p><p>检索层：Hit@K 是至少命中一个目标的查询比例；Mean Recall@K 是各查询目标召回比例的均值；MRR@K 是首个命中排名倒数的均值。可调整切分、召回和排序，在相同查询集及 K 下比较。</p></details>'


def render_report(data):
    def esc(value):
        return html.escape(str(value), quote=True)
    docs = data.get('documents', [])
    chunks = data.get('chunks', [])
    issues = data.get('issues', [])
    stats = data.get('stats', {})
    counts = stats.get('issue_counts', {}).get('severity', {})
    ev = data.get('eval')
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG 诊断报告</title>', '''<style>body{font:15px/1.6 system-ui,sans-serif;background:#f4f6fa;color:#17243b;margin:0}main{max-width:1200px;margin:auto;padding:24px}h1,h2{color:#173b70}.grid{display:flex;flex-wrap:wrap;gap:12px}.card,section{background:white;border:1px solid #dce4ef;border-radius:10px;padding:14px;margin:12px 0}.metric{min-width:120px;flex:1}.metric b{display:block;font-size:21px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.a{background:#dcecff}.b{background:#e0f4e8}.overlap{background:#ffd99b;text-decoration:underline}.structural{outline:2px dotted #c44}.badge{background:#ffe6d8;padding:2px 6px;border-radius:5px;margin:2px}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;text-align:left;padding:8px;overflow-wrap:anywhere}select{padding:8px;max-width:100%}.muted{color:#62718a}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr))}.metric{min-width:0}.metric b{font-size:16px;overflow-wrap:anywhere}.tip{position:relative;display:inline-block;background:#20538b;color:white;border-radius:50%;width:19px;text-align:center;cursor:help}.bubble{display:none;position:absolute;z-index:5;top:24px;left:0;width:min(220px,70vw);padding:8px;background:#142a46;color:white;font-size:13px;line-height:1.5;text-align:left}.tip:hover .bubble,.tip:focus .bubble{display:block}.metric:nth-child(4n) .bubble{left:auto;right:0}.columns{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px}.pane{max-height:70vh;overflow:auto;min-width:0}.a{background:#c7e1ff;border-left:4px solid #1264b3}.b{background:#c2efd2;border-left:4px solid #148146}.overlap{background:#ffcc75;border-bottom:3px solid #ae6100}.marker{background:#173b70;color:white;font-weight:bold}.selected{outline:3px solid red}.chunk-card{cursor:pointer}.scroll{overflow-x:auto}table{table-layout:fixed}@media(max-width:900px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.columns{grid-template-columns:1fr}.pane{max-height:none}.metric:nth-child(2n) .bubble{left:auto;right:0}}@media(max-width:430px){.grid{grid-template-columns:1fr}.metric .bubble{left:0!important;right:auto!important}}</style><main><h1>RAG 诊断报告</h1><div class="grid">''']
    metrics = [('文档数', len(docs)), ('总块数', len(chunks)), ('字符 min / p50 / p90 / max', ' / '.join(str(stats.get(k, 0)) for k in ('char_min','char_p50','char_p90','char_max'))), ('估算 Token', stats.get('token_total', 0)), ('Error / Warn', f"{counts.get('error', 0)} / {counts.get('warn', 0)}")]
    if ev is not None:
        k = ev.get('k', 0)
        metrics += [(f'Hit@{k}', ev.get('hit_rate_at_k', 0)), (f'Mean Recall@{k}', ev.get('mean_recall_at_k', 0)), (f'MRR@{k}', ev.get('mrr_at_k', 0))]
    for label, value in metrics:
        out.append(f'<div class="card metric">{esc(label)} {tip({"文档数":"参与诊断的文档数量。","总块数":"切分后的总块数。","字符 min / p50 / p90 / max":"全部块的字符长度分布。","估算 Token":"所有块的估算 Token 数之和。","Error / Warn":"硬伤与分布告警次数。"}.get(label, "至少命中一个目标的查询比例。" if label.startswith("Hit@") else "各查询目标召回比例的平均值。" if label.startswith("Mean Recall@") else "首个命中排名倒数的平均值。"))}<b>{esc(value)}</b></div>')
    out.append('</div>'+reference()+'<section><h2>文档切分体检</h2>')
    if docs:
        out.append('<label>选择文档 <select id="doc-select">')
        for i, d in enumerate(docs): out.append(f'<option value="{i}">{esc(d["doc_id"])}</option>')
        out.append('</select></label>')
        for i, d in enumerate(docs):
            relevant = [c for c in chunks if c['doc_id'] == d['doc_id']]
            out.append(f'<div class="document" data-index="{i}"'+ (' hidden' if i else '') + '><div class="columns"><div class="pane"><h3>原文切分高亮</h3><p>图例：<span class="a">交替块 A</span> <span class="b">交替块 B</span> <span class="overlap">重叠区</span> <span class="structural">含告警块</span></p><pre>')
            text = d['text']; boundaries = {0, len(text)}
            for c in relevant:
                boundaries.update((max(0, min(len(text), c['start_offset'])), max(0, min(len(text), c['end_offset']))))
            points = sorted(boundaries)
            for start, end in zip(points, points[1:]):
                for j,c in enumerate(relevant):
                    if c['start_offset'] == start: out.append(f'<span id="block-{i}-{j}" class="marker">[#{j}]</span>')
                active = [(j,c) for j,c in enumerate(relevant) if c['start_offset'] <= start and c['end_offset'] >= end]
                if active:
                    j,c = active[-1]; overlap = j > 0 and start < relevant[j-1]['end_offset']
                    marks = ', '.join(x['rule'] for x in issues if x.get('doc_id') == d['doc_id'] and x.get('chunk_id') == c['chunk_id'])
                    structural = ' structural' if marks else ''
                    out.append(f'<span class="{"overlap" if overlap else ("a" if j % 2 == 0 else "b")}{structural}" data-block="block-{i}-{j}" title="{esc(c["chunk_id"])} {esc(marks)}">{esc(text[start:end])}</span>')
                else: out.append(esc(text[start:end]))
            out.append('</pre></div><div class="pane"><h3>块明细</h3>')
            if not relevant: out.append('<p class="muted">没有切分块</p>')
            for j, c in enumerate(relevant):
                badges = ' '.join(f'<span class="badge">{esc(x["severity"])}: {esc(rule_label(x["rule"]))}</span>' for x in issues if x.get('chunk_id') == c['chunk_id'] and x.get('doc_id') == c['doc_id'])
                out.append(f'<div class="card chunk-card" tabindex="0" role="button" data-target="block-{i}-{j}"><b>[#{j}] {esc(c["chunk_id"])}</b> · {esc(" / ".join(c.get("heading_path", [])))}<br>字符 {esc(c["char_len"])} · Token {esc(c["est_tokens"])} · 重叠 {esc(c.get("meta", {}).get("overlap_chars", 0))} {badges}<pre>{esc(c["text"])}</pre></div>')
            out.append('</div></div></div>')
    else: out.append('<p class="muted">没有文档</p>')
    out.append('</section><section><h2>体检告警汇总</h2>')
    if issues:
        out.append('<div class="scroll"><table><thead><tr><th>级别</th><th>规则</th><th>文档</th><th>块 ID</th><th>说明</th></tr></thead><tbody>')
        for issue in issues: out.append('<tr>' + ''.join(f'<td>{esc(rule_label(issue.get(k, "")) if k == 'rule' else issue.get(k, ""))}</td>' for k in ('severity','rule','doc_id','chunk_id','message')) + '</tr>')
        out.append('</tbody></table></div>')
    else: out.append('<p class="muted">没有告警</p>')
    out.append('</section>')
    if ev is not None:
        out.append('<section><h2>检索评测明细</h2>')
        lookup = {c['chunk_id']: c for c in chunks}
        for result in ev.get('results', []):
            out.append(f'<div class="card"><b>{esc(result["query_id"])}</b> {esc(result["query"])}<p>Hit: {esc(result["hit_at_k"])} · Recall: {esc(result["recall_at_k"])} · MRR: {esc(result["mrr_at_k"])}</p><p>命中目标: {esc(", ".join(result["matched_targets"]) or "无")}<br>漏召目标: {esc(", ".join(result["missed_targets"]) or "无")}</p>')
            for hit in result['hits']:
                out.append(f'<p>#{esc(hit["rank"])} {esc(hit["chunk_id"])} · 分数 {hit["score"]:.4f}<details><summary>查看命中片段</summary><pre>{esc(lookup.get(hit["chunk_id"], {}).get("text", ""))}</pre></details></p>')
            out.append('</div>')
        if not ev.get('results'): out.append('<p class="muted">没有评测结果</p>')
        out.append('</section>')
    out.append('''</main><script>const s=document.getElementById('doc-select');if(s)s.addEventListener('change',()=>document.querySelectorAll('.document').forEach(d=>d.hidden=d.dataset.index!==s.value));function go(c){const el=document.getElementById(c.dataset.target);if(!el)return;document.querySelectorAll('.selected').forEach(x=>x.classList.remove('selected'));el.classList.add('selected');document.querySelectorAll('[data-block="'+c.dataset.target+'"]').forEach(x=>x.classList.add('selected'));el.scrollIntoView({behavior:'smooth',block:'center'});}document.querySelectorAll('.chunk-card').forEach(c=>{c.addEventListener('click',()=>go(c));c.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go(c)}})});</script></html>''')
    return ''.join(out)


def render_compare_html(diff):
    e = lambda value: html.escape(str(value), quote=True)
    out = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>A/B 策略对比</title><style>body{font:15px/1.6 system-ui,sans-serif;background:#f2f5fa;color:#17243b}main{max-width:1200px;margin:auto;padding:24px}section,.reference{background:white;padding:16px;margin:12px 0;border-radius:8px}.warning{background:#fff0c2;padding:16px;border:2px solid #b85c00}.good{color:green}.bad{color:#b41f2b}.tip{position:relative;display:inline-block;background:#20538b;color:white;border-radius:50%;width:19px;text-align:center}.bubble{display:none;position:absolute;z-index:5;left:0;top:22px;width:200px;background:#142a46;color:white;padding:8px}.tip:hover .bubble,.tip:focus .bubble{display:block}table{width:100%;table-layout:fixed}td,th{text-align:left;overflow-wrap:anywhere;padding:8px;border-bottom:1px solid #ddd}.columns{display:grid;grid-template-columns:1fr 1fr;gap:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}@media(max-width:700px){.columns{grid-template-columns:1fr}}</style><main><h1>A/B 策略对比</h1>']
    if diff['k_mismatch'] or diff['only_in_base'] or diff['only_in_cand']:
        out.append(f'<div class="warning">比较条件差异：base K={diff["base_k"]}，cand K={diff["cand_k"]}；仅基线 {len(diff["only_in_base"])} 条，仅候选 {len(diff["only_in_cand"])} 条。</div>')
    out.extend([reference(),'<section><h2>整体指标</h2><table><tr><th>指标</th><th>base</th><th>cand</th><th>delta (cand - base)</th></tr>'])
    for name,base in diff['base'].items():
        delta=diff['delta'][name]; direction=-1 if name in ('lint_error_count','lint_warn_count') else (1 if name in ('hit_rate_at_k','mean_recall_at_k','mrr_at_k') else 0)
        color='good' if delta*direction>0 else 'bad' if delta*direction<0 else ''
        out.append(f'<tr><td>{e(name)} {tip("候选指标减去基线指标。")}</td><td>{e(base)}</td><td>{e(diff["cand"][name])}</td><td class="{color}">{delta:+.4f}</td></tr>')
    out.append('</table></section>')
    for group,title in [('regressed','退化 Bad Case'),('improved','提升'),('only_in_base','仅基线'),('only_in_cand','仅候选'),('unchanged','无变化')]:
        out.append(f'<section><h2>{title} ({len(diff[group])})</h2>')
        for row in diff[group]:
            out.append(f'<article><h3>{e(row["query_id"])}</h3><p>新增命中：{e(", ".join(row["added_matched_targets"]) or "无")} · 丢失命中：{e(", ".join(row["lost_matched_targets"]) or "无")}</p><div class="columns">')
            for side in ('base','cand'):
                item=row[side]
                if item is None: out.append(f'<div>{side}：-</div>'); continue
                out.append(f'<div><b>{side}</b><details><summary>查询正文</summary><pre>{e(item["query"])}</pre></details><p>Hit: {e(item["hit_at_k"])} · Recall: {e(item["recall_at_k"])} · MRR: {e(item["mrr_at_k"])}</p><p>命中目标：{e(", ".join(item["matched_targets"]) or "无")}<br>漏召目标：{e(", ".join(item["missed_targets"]) or "无")}</p>')
                if not item['hits']: out.append('<p>Top-K：无</p>')
                for hit in item['hits']: out.append(f'<div>#{hit["rank"]} {e(hit["chunk_id"])} · {e(hit["doc_id"])} · {hit["score"]:.4f}</div>')
                out.append('</div>')
            out.append('</div></article>')
        if not diff[group]: out.append('<p>无</p>')
        out.append('</section>')
    return ''.join(out)+'</main></html>'
