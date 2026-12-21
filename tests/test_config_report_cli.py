import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from rag_probe.cli import write_outputs
import zipfile

from rag_probe.config import assemble_config
from rag_probe.html_report import render_report
from rag_probe.models import ConfigError

ROOT = Path(__file__).resolve().parents[1]

class ConfigReportCliTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
    def run_cli(self, *args, pyz=None):
        env = os.environ.copy(); env['PYTHONIOENCODING'] = 'utf-8'; env['PYTHONPATH'] = str(ROOT) if pyz is None else ''
        return subprocess.run([sys.executable, *(['-m', 'rag_probe'] if pyz is None else [str(pyz)]), *map(str, args)], cwd=self.root, env=env, text=True, capture_output=True, encoding='utf-8')
    def test_config(self):
        c = assemble_config(); self.assertEqual(c['top_k'], 5); self.assertIs(c['splitter'].tokenizer, c['tokenizer']); self.assertIs(c['retriever'].tokenizer, c['tokenizer'])
        p = self.root / 'config.json'
        for raw in ('{"eval":{"top_k":true}}', '{"x":1}', '{"x":1,"x":2}', '{"eval":{"top_k":NaN}}', '{"lint":{"min_chars":5,"max_chars":4}}'):
            p.write_text(raw, encoding='utf-8')
            with self.assertRaises(ConfigError): assemble_config(p)
        p.write_text('{"splitter":{"type":"builtin:fixed","options":{"chunk_size":17}},"eval":{"top_k":2}}', encoding='utf-8')
        c = assemble_config(p); self.assertEqual(c['splitter'].size, 17); self.assertEqual(c['top_k'], 2)
    def test_report(self):
        malicious = '</script><script>alert(1)</script><img onerror=alert(1)>'
        data = {'documents':[{'doc_id': malicious, 'text': malicious}], 'chunks':[], 'issues':[], 'stats':{}, 'eval':{'k':3,'hit_rate_at_k':1,'mean_recall_at_k':0.5,'mrr_at_k':1,'results':[]}}
        report = render_report(data)
        self.assertNotIn('<img onerror', report); self.assertNotIn('<script>alert(1)', report); self.assertIn('&lt;/script&gt;', report); self.assertIn('Mean Recall@3', report)
        self.assertNotIn('http://', report); self.assertNotIn('https://', report); self.assertIn('没有文档', render_report({}))
    def test_cli(self):
        self.assertEqual(self.run_cli('init').returncode, 0)
        self.assertEqual(self.run_cli('init').returncode, 2)
        self.assertEqual(self.run_cli('init', '--force').returncode, 0)
        for command in ('inspect','eval'):
            for f in ('out.json','out.html'):
                (self.root/f).unlink(missing_ok=True)
            args = [command, '--input', 'docs', '--out-json', 'out.json', '--out-html', 'out.html']
            if command == 'eval': args += ['--cases','eval_cases.jsonl']
            result = self.run_cli(*args); self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((self.root/'out.html').exists()); self.assertTrue(json.loads((self.root/'out.json').read_text(encoding='utf-8'))['chunks'])
        (self.root/'docs'/'nested').mkdir(); (self.root/'docs'/'nested'/'sample.md').write_text('same name',encoding='utf-8')
        (self.root/'out.json').unlink()
        result = self.run_cli('inspect','--input','docs','--out-json','out.json'); self.assertEqual(result.returncode, 0, result.stderr)
        ids = [x['doc_id'] for x in json.loads((self.root/'out.json').read_text(encoding='utf-8'))['documents']]; self.assertEqual(ids, ['nested/sample.md','sample.md'])
        (self.root/'bad.json').write_text('{"eval":{"top_k":NaN}}',encoding='utf-8'); (self.root/'out.html').write_text('old',encoding='utf-8')
        result=self.run_cli('inspect','--input','docs','--config','bad.json','--out-html','out.html'); self.assertEqual(result.returncode,2); self.assertEqual((self.root/'out.html').read_text(encoding='utf-8'),'old')
        self.assertEqual(self.run_cli('eval','--input','docs','--cases','missing').returncode,2)
    def test_output_failure_preserves_existing(self):
        first = self.root / 'old.json'; first.write_text('old', encoding='utf-8')
        bad = self.root / 'directory'; bad.mkdir()
        with self.assertRaises(ConfigError):
            write_outputs([(first, 'new'), (bad, 'invalid')])
        self.assertEqual(first.read_text(encoding='utf-8'), 'old')
        second = self.root / 'second.html'
        real_link = os.link
        def fail_second(src, dst):
            if Path(dst) == second: raise OSError('simulated failure')
            return real_link(src, dst)
        first.unlink()
        with patch('rag_probe.cli.os.link', side_effect=fail_second):
            with self.assertRaises(OSError): write_outputs([(first, 'new'), (second, 'new html')])
        self.assertFalse(first.exists())
        self.assertFalse(second.exists())
    def test_zipapp_four_plugins(self):
        plugin = self.root/'custom.py'
        plugin.write_text('''from rag_probe.models import BaseLoader, BaseSplitter, BaseTokenizer, BaseRetriever, Document\nfrom rag_probe.splitters import FixedSplitter\nclass Loader(BaseLoader):\n    extensions=(".custom",)\n    def load(self,path,*,doc_id=None): return Document(doc_id,str(path),path.read_text(encoding="utf-8"))\nclass Tokenizer(BaseTokenizer):\n    def tokenize(self,text): return text.lower().split()\n    def estimate_tokens(self,text): return len(text.split())\nclass Splitter(BaseSplitter):\n    def split(self,doc): return FixedSplitter({"chunk_size":100}).split(doc)\nclass Retriever(BaseRetriever):\n    def index(self,chunks): self.chunks=chunks\n    def search(self,query,top_k=5): return [(c.chunk_id,1.0) for c in self.chunks[:top_k]]\n''', encoding='utf-8')
        config={'loaders':[{'type':'plugin','path':'custom.py:Loader'}]}
        for key, cls in [('tokenizer','Tokenizer'),('splitter','Splitter'),('retriever','Retriever')]: config[key]={'type':'plugin','path':'custom.py:'+cls}
        (self.root/'conf.json').write_text(json.dumps(config),encoding='utf-8')
        (self.root/'data.custom').write_text('hello world',encoding='utf-8')
        (self.root/'cases.jsonl').write_text('{"query_id":"q","query":"hello","expected_substrings":["hello"]}\n',encoding='utf-8')
        old_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            c=assemble_config(self.root/'conf.json')
        finally:
            os.chdir(old_cwd)
        self.assertEqual(type(c['tokenizer']).__name__, 'Tokenizer')
        pyz=self.root/'candidate.pyz'; result=self.run_cli('pack','--out',pyz); self.assertEqual(result.returncode,0,result.stderr)
        with zipfile.ZipFile(pyz) as z:
            names=z.namelist(); self.assertIn('__main__.py',names); self.assertTrue(all(n == '__main__.py' or n == 'rag_probe/' or (n.startswith('rag_probe/') and n.endswith('.py')) for n in names), names)
        args=['eval','--input',self.root/'data.custom','--config',self.root/'conf.json','--cases',self.root/'cases.jsonl','--out-json',self.root/'result.json','--out-html',self.root/'result.html']
        first=self.run_cli(*args); self.assertEqual(first.returncode,0,first.stderr)
        result_json=(self.root/'result.json').read_bytes(); result_html=(self.root/'result.html').read_bytes()
        (self.root/'result.json').unlink(); (self.root/'result.html').unlink()
        second=self.run_cli(*args,pyz=pyz); self.assertEqual(second.returncode,first.returncode,second.stderr)
        self.assertEqual(result_json,(self.root/'result.json').read_bytes()); self.assertEqual(result_html,(self.root/'result.html').read_bytes())
        if os.environ.get('RAG_PROBE_VERIFY_DIST') == '1':
            (self.root/'result.json').unlink(); (self.root/'result.html').unlink()
            dist=self.run_cli(*args,pyz=ROOT/'dist'/'rag-probe.pyz'); self.assertEqual(dist.returncode,0,dist.stderr)
            self.assertEqual(result_json,(self.root/'result.json').read_bytes()); self.assertEqual(result_html,(self.root/'result.html').read_bytes())

class SecondRoundTests(ConfigReportCliTests):
    def test_inspect_missing_embedding_key(self):
        document=self.root/'doc.txt'; document.write_text('hello',encoding='utf-8')
        cases=self.root/'cases.jsonl'; cases.write_text('{"query_id":"q","query":"hello","expected_substrings":["hello"]}\n',encoding='utf-8')
        http={'type':'builtin:http_embedding','options':{'url':'http://127.0.0.1:1','model':'fake','headers':{'Authorization':'${RAG_PROBE_MISSING_KEY_TEST}'}}}
        for spec in (http,{'type':'builtin:rrf','options':{'retrievers':[{'type':'builtin:bm25'},http]}}):
            conf=self.root/'config.json'; conf.write_text(json.dumps({'retriever':spec}),encoding='utf-8')
            with patch.dict(os.environ, {'RAG_PROBE_MISSING_KEY_TEST':''}):
                a=self.run_cli('inspect','--input',document,'--config',conf)
                b=self.run_cli('eval','--input',document,'--config',conf,'--cases',cases)
            self.assertEqual(a.returncode,0,a.stderr); self.assertEqual(b.returncode,2)
            self.assertNotIn('Bearer secret',b.stderr)

    def test_compare_and_export(self):
        from test_diff_exporter import report, row
        a=report(row('down'),row('up',False),row('old',False))
        b=report(row('down',False),row('up'),row('new'),k=5)
        b['eval']['results'][2]['query']='</script><script>alert(1)</script>'
        for name,data in [('a.json',a),('b.json',b)]: (self.root/name).write_text(json.dumps(data),encoding='utf-8')
        result=self.run_cli('compare','--base','a.json','--cand','b.json','--out-json','diff.json','--out-html','diff.html')
        self.assertEqual(result.returncode,0,result.stderr); self.assertIn('k_mismatch True',result.stdout)
        diff=json.loads((self.root/'diff.json').read_text(encoding='utf-8'))
        for group in ('regressed','improved','only_in_base','only_in_cand'): self.assertEqual(len(diff[group]),1)
        page=(self.root/'diff.html').read_text(encoding='utf-8'); self.assertNotIn('<script>alert(1)',page); self.assertIn('&lt;/script&gt;',page)
        self.assertNotIn('https://',page); self.assertNotIn('http://',page)
        self.assertEqual(self.run_cli('compare','--base','a.json','--cand','b.json','--out-json','diff.json').returncode,2)
        for field in ('doc','chunk'):
            out=field+'.jsonl'; r=self.run_cli('export','--input','a.json','--out',out,'--id-field',field)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads((self.root/out).read_text(encoding='utf-8').splitlines()[0])['retrieved_ids'], ['z','d'] if field=='doc' else list('abc'))
            before=(self.root/out).read_bytes(); self.assertEqual(self.run_cli('export','--input','bad','--out',out).returncode,2); self.assertEqual((self.root/out).read_bytes(),before)

    def test_report_details(self):
        from test_diff_exporter import report, row
        data=report(row('q')); data.update(documents=[],issues=[{'severity':'error','rule':'broken_table','doc_id':'a','chunk_id':'a','message':'</script>'}])
        page=render_report(data)
        for text in ('指标口径与排查参考','tabindex="0"','表格截断','1.0000','漏召目标','&lt;/script&gt;'): self.assertIn(text,page)
        self.assertNotIn('http://',page); self.assertNotIn('https://',page)

if __name__ == '__main__': unittest.main()
