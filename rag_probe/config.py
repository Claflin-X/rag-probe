from pathlib import Path
import json
from .models import ConfigError, BaseLoader, BaseTokenizer, BaseSplitter, BaseRetriever
from .plugins import load_plugin
from .retrieval import CjkBigramTokenizer, BM25Retriever
from .splitters import FixedSplitter, RecursiveSplitter, MarkdownSplitter


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f'duplicate key: {key}')
            result[key] = value
        return result
    def constant(value):
        raise ValueError(f'invalid number: {value}')
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ConfigError(f'{name} must be a positive integer')
    return value


def assemble_config(path=None):
    try:
        base = Path(path).resolve().parent if path else Path.cwd()
        data = strict_json(Path(path).read_text(encoding='utf-8-sig')) if path else {}
        if not isinstance(data, dict) or set(data) - {'loaders', 'tokenizer', 'splitter', 'retriever', 'lint', 'eval'}:
            raise ValueError('config must be an object with known keys')
        def component(spec, default, builtins, baseclass, tokenizer=None):
            if not isinstance(spec, dict) or set(spec) - {'type', 'path', 'options'}:
                raise ValueError('invalid component configuration')
            kind = spec.get('type', default)
            options = spec.get('options', {})
            if not isinstance(options, dict):
                raise ValueError('component options must be an object')
            if kind == 'plugin':
                if not isinstance(spec.get('path'), str) or not spec['path']:
                    raise ValueError('plugin path required')
                return load_plugin(spec['path'], baseclass, options, base_dir=base)
            if not isinstance(kind, str) or kind not in builtins or 'path' in spec:
                raise ValueError(f'unknown component type: {kind}')
            allowed_options = {
                'builtin:cjk_bigram': set(),
                'builtin:fixed': {'chunk_size', 'chunk_overlap'},
                'builtin:recursive': {'chunk_size', 'chunk_overlap', 'separators'},
                'builtin:markdown': {'chunk_size', 'chunk_overlap', 'separators', 'protect_code_blocks', 'protect_tables'},
                'builtin:bm25': {'k1', 'b', 'include_heading_path'},
            }
            if set(options) - allowed_options[kind]:
                raise ValueError(f'unknown options for {kind}')
            for key in ('protect_code_blocks', 'protect_tables', 'include_heading_path'):
                if key in options and type(options[key]) is not bool:
                    raise ValueError(f'{key} must be boolean')
            if tokenizer is None:
                return builtins[kind](options)
            return builtins[kind](options, tokenizer=tokenizer)
        loaders_spec = data.get('loaders', [])
        if not isinstance(loaders_spec, list):
            raise ValueError('loaders must be a list')
        loaders = [component(s, None, {}, BaseLoader) for s in loaders_spec]
        for loader in loaders:
            if not isinstance(loader.extensions, tuple) or not loader.extensions or not all(isinstance(x, str) and x.startswith('.') for x in loader.extensions):
                raise ValueError('loader extensions must be a nonempty tuple of extensions')
        tokenizer = component(data.get('tokenizer', {}), 'builtin:cjk_bigram', {'builtin:cjk_bigram': CjkBigramTokenizer}, BaseTokenizer)
        splitter = component(data.get('splitter', {}), 'builtin:markdown', {'builtin:fixed': FixedSplitter, 'builtin:recursive': RecursiveSplitter, 'builtin:markdown': MarkdownSplitter}, BaseSplitter, tokenizer)
        retriever = component(data.get('retriever', {}), 'builtin:bm25', {'builtin:bm25': BM25Retriever}, BaseRetriever, tokenizer)
        lint = data.get('lint', {})
        ev = data.get('eval', {})
        if not isinstance(lint, dict) or set(lint) - {'min_chars', 'max_chars'} or not isinstance(ev, dict) or set(ev) - {'top_k'}:
            raise ValueError('invalid lint or eval configuration')
        minimum = positive(lint.get('min_chars', 40), 'min_chars')
        maximum = positive(lint.get('max_chars', 1200), 'max_chars')
        if minimum > maximum:
            raise ValueError('min_chars exceeds max_chars')
        return {'loaders': loaders, 'tokenizer': tokenizer, 'splitter': splitter, 'retriever': retriever, 'lint': {'min_chars': minimum, 'max_chars': maximum}, 'top_k': positive(ev.get('top_k', 5), 'top_k')}
    except ConfigError:
        raise
    except Exception as exc:
        raise ConfigError(f'Invalid configuration: {exc}') from exc
