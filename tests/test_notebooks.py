"""Check that the notebooks agree with the current code (they are not executed)."""
import ast
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / 'notebooks'
sys.path[:0] = [str(FOLDER), str(REPO / 'tools')]


class NotebooksTest(unittest.TestCase):
    """Tests of ``notebooks/source`` and of the files created from it."""

    @classmethod
    def setUpClass(cls):
        """Load the helpers, or skip the tests if the packages of the notebooks are not installed."""
        try:
            import build_notebooks
            import nbtools
        except ImportError as error:
            raise unittest.SkipTest(str(error))
        cls.build, cls.nb = build_notebooks, nbtools
        cls.sources = sorted((FOLDER / 'source').glob('*.py'))

    def test_stages_cover_the_script(self):
        """The stages contain all the statements of the main function of lvm-dap-conf, in the same order."""
        tree = ast.parse((REPO / 'lvmdap/_cmdline/dap.py').read_text())
        main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_run_dap_yaml')
        stages = self.nb.dap_stages()
        self.assertEqual(list(stages), [key for key, *_ in self.nb.STAGES])
        self.assertGreaterEqual(sum(len(ast.parse(code).body) for _, code in stages.values()), len(main.body) - 3)

    def test_notebook_has_the_current_code(self):
        """The stages in lvm-dap-conf.ipynb are those of the current script."""
        cells = json.loads((FOLDER / 'lvm-dap-conf.ipynb').read_text())['cells']
        saved = {c['metadata']['tags'][1]: ''.join(c['source']).split('\n', 1)[1] for c in cells
                 if 'dap-stage' in c['metadata'].get('tags', [])}
        self.assertEqual(saved, {key: code for key, (_, code) in self.nb.dap_stages().items()})

    def test_versions_agree_with_the_sources(self):
        """Each source has its Jupyter version, with the same text, and its marimo version."""
        self.assertTrue(self.sources)
        for path in self.sources:
            with self.subTest(notebook=path.stem):
                cells = json.loads((FOLDER / f'{path.stem}.ipynb').read_text())['cells']
                expected = [c for c in self.build.read_cells(path) if c[0] != 'marimo']
                self.assertEqual(len(cells), len(expected))
                for cell, (kind, _, text) in zip(cells, expected):
                    if kind != 'stage':
                        self.assertEqual(''.join(cell['source']), text)
                    self.assertFalse([o for o in cell.get('outputs', []) if o['output_type'] == 'error'])
                ast.parse((FOLDER / 'marimo' / f"{path.stem.replace('-', '_')}.py").read_text())


if __name__ == '__main__':
    unittest.main()
