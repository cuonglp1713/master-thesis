"""Offline guard: never print a detected credential in test diagnostics."""
import ast
import json
import re
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {'.py', '.ipynb', '.md', '.json', '.yaml', '.yml', '.toml', '.sh', '.txt', '.csv', '.lock'}
PATTERNS = {
    'Hugging Face token': re.compile(r'hf_[A-Za-z0-9]{25,}'),
    'OpenAI-style key': re.compile(r'sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{25,}'),
    'GitHub token': re.compile(r'(?:gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[A-Za-z0-9_]{30,})'),
}
LEGACY_NOTEBOOKS = (
    'notebooks/0. Review Past Experiment.ipynb',
    'src/EDU_Training Llama3_18k_samples.ipynb',
    'src/LAW_Training Llama3.1_90k_samples copy.ipynb',
    'src/LAW_Training Llama3.1_90k_samples.ipynb',
    'src/MEDICAL_Training Llama3.1_120k_samples.ipynb',
    'src/Training Llama3.1 for labeling.ipynb',
    'src/WIKI_Training Llama3.1_150k_samples.ipynb',
)


class CredentialHygieneTest(unittest.TestCase):
    def test_current_repository_text_has_no_credential_literals(self):
        names = subprocess.check_output(
            ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT,
        ).decode().split('\0')
        findings = []
        for name in filter(None, names):
            path = ROOT / name
            if not path.is_file():
                continue
            if path.name == '.env':
                findings.append((name, 'credential file must remain ignored'))
            if path.suffix not in TEXT_SUFFIXES:
                continue
            text = path.read_text(errors='replace')
            for label, pattern in PATTERNS.items():
                if pattern.search(text):
                    findings.append((name, label))
        self.assertEqual([], findings, 'Paths/types only; credential values are never logged.')

    def test_legacy_notebook_authentication_reads_hf_token_environment(self):
        for name in LEGACY_NOTEBOOKS:
            with self.subTest(notebook=name):
                doc = json.loads((ROOT / name).read_text())
                source = ''.join(doc['cells'][0]['source'])
                tree = ast.parse(source)
                self.assertTrue(any(
                    isinstance(node, ast.Import) and any(a.name == 'os' for a in node.names)
                    for node in tree.body
                ))
                self.assertTrue(any(
                    isinstance(node, ast.Subscript)
                    and isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id == 'os'
                    and node.value.attr == 'environ'
                    and isinstance(node.slice, ast.Constant)
                    and node.slice.value == 'HF_TOKEN'
                    for node in ast.walk(tree)
                ))


if __name__ == '__main__':
    unittest.main()
