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
            args = [command, '--input', 'docs', '--out-json', 'out.json', '--out-html', 'out.html']
            if command == 'eval': args += ['--cases','eval_cases.jsonl']
            result = self.run_cli(*args); self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((self.root/'out.html').exists()); self.assertTrue(json.loads((self.root/'out.json').read_text(encoding='utf-8'))['chunks'])
        (self.root/'docs'/'nested').mkdir(); (self.root/'docs'/'nested'/'sample.md').write_text('same name',encoding='utf-8')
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
        second = self.root / 'second.html'; second.write_text('old html', encoding='utf-8')
        real_replace = os.replace
        def fail_second(src, dst):
            if Path(dst) == second: raise OSError('simulated failure')
            return real_replace(src, dst)
        with patch('rag_probe.cli.os.replace', side_effect=fail_second):
            with self.assertRaises(OSError): write_outputs([(first, 'new'), (second, 'new html')])
        self.assertEqual(first.read_text(encoding='utf-8'), 'old')
        self.assertEqual(second.read_text(encoding='utf-8'), 'old html')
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
        pyz=ROOT/'dist'/'rag-probe.pyz'; result=self.run_cli('pack','--out',pyz); self.assertEqual(result.returncode,0,result.stderr)
        with zipfile.ZipFile(pyz) as z:
            names=z.namelist(); self.assertIn('__main__.py',names); self.assertTrue(all(n == '__main__.py' or n == 'rag_probe/' or (n.startswith('rag_probe/') and n.endswith('.py')) for n in names), names)
        args=['eval','--input',self.root/'data.custom','--config',self.root/'conf.json','--cases',self.root/'cases.jsonl','--out-json',self.root/'result.json','--out-html',self.root/'result.html']
        first=self.run_cli(*args); self.assertEqual(first.returncode,0,first.stderr)
        result_json=(self.root/'result.json').read_bytes(); result_html=(self.root/'result.html').read_bytes()
        second=self.run_cli(*args,pyz=pyz); self.assertEqual(second.returncode,first.returncode,second.stderr)
        self.assertEqual(result_json,(self.root/'result.json').read_bytes()); self.assertEqual(result_html,(self.root/'result.html').read_bytes())

if __name__ == '__main__': unittest.main()
