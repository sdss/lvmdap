"""Build the Jupyter and marimo versions of the notebooks from one source.

Each file ``notebooks/source/NAME.py`` is divided into cells by lines that start with ``# %%``:

* ``# %% [markdown]``  text; the lines start with ``# ``.
* ``# %%``             code, for both versions.
* ``# %% stage KEY``   one stage of ``lvm-dap-conf``; see ``nbtools.STAGES``. The Jupyter version contains the code of
  the current ``lvmdap/_cmdline/dap.py``; the marimo version runs the same code and shows it in a folded panel.
* ``# %% jupyter`` and ``# %% marimo``  code for only one of the versions, e.g. the interactive controls.

In marimo a variable can be defined by one cell only. Then, the cells that define variables which no other cell needs
are written as functions. The variables created by the stages are taken from the dictionary ``dap``.

Usage: python tools/build_notebooks.py [--execute] [--jupyter-only] [NAME ...]
"""
import ast
import builtins
import re
import shutil
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

REPO = Path(__file__).resolve().parents[1]
FOLDER = REPO / 'notebooks'
sys.path[:0] = [str(FOLDER), str(REPO)]
KERNEL = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
          'language_info': {'name': 'python'}}


def read_cells(path):
    """Return the cells of a source file as a list of ``(kind, argument, text)``."""
    cells = []
    for block in re.split(r'(?m)^# %%', path.read_text())[1:]:
        head, _, text = block.partition('\n')
        words = head.split()
        kind = words[0].strip('[]') if words else 'code'
        if kind == 'markdown':
            text = re.sub(r'(?m)^# ?', '', text)
        cells.append((kind, words[1] if len(words) > 1 else '', text.strip()))
    return cells


def names(code):
    """Return the global names that a cell defines and those it needs."""
    tree = ast.parse(code)
    defined, needed = set(), set()

    def visit(node, local):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if local is None:
                defined.add(node.name)
            else:
                local.add(node.name)
            inner = {a.arg for a in ast.walk(node) if isinstance(a, ast.arg)}
            inner |= {a.id for a in ast.walk(node) if isinstance(a, ast.Name) and isinstance(a.ctx, ast.Store)}
            for child in ast.walk(node):
                if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id not in inner:
                    needed.add(child.id)
            return
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            inner = {a.arg for a in ast.walk(node) if isinstance(a, ast.arg)}
            inner |= {a.id for a in ast.walk(node) if isinstance(a, ast.Name) and isinstance(a.ctx, ast.Store)}
            needed.update(a.id for a in ast.walk(node)
                          if isinstance(a, ast.Name) and isinstance(a.ctx, ast.Load) and a.id not in inner)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            defined.update((a.asname or a.name).split('.')[0] for a in node.names)
        if isinstance(node, ast.Name):
            (needed if isinstance(node.ctx, ast.Load) else defined).add(node.id)
        for child in ast.iter_child_nodes(node):
            visit(child, local)

    visit(tree, None)
    return defined, needed - set(dir(builtins))


def jupyter(path, execute):
    """Write, and optionally run, the Jupyter version."""
    import nbtools
    stages = nbtools.dap_stages() if '# %% stage' in path.read_text() else {}
    notebook = nbf.v4.new_notebook(metadata=KERNEL)
    for number, (kind, argument, text) in enumerate(read_cells(path)):
        if kind == 'marimo':
            continue
        if kind == 'markdown':
            cell = nbf.v4.new_markdown_cell(text)
        elif kind == 'stage':
            title, code = stages[argument]
            cell = nbf.v4.new_code_cell(f'# {title}: code of lvmdap/_cmdline/dap.py, stage {argument!r}\n{code}')
            cell.metadata = {'tags': ['dap-stage', argument]}
        else:
            cell = nbf.v4.new_code_cell(text)
        cell['id'] = f'cell-{number:03d}'
        notebook.cells.append(cell)
    if execute:
        from nbclient import NotebookClient
        NotebookClient(notebook, timeout=3000, kernel_name='python3',
                       resources={'metadata': {'path': str(FOLDER)}}).execute()
        for cell in notebook.cells:                       # no progress bars, times and long texts in the repository
            cell.metadata.pop('execution', None)
            for output in cell.get('outputs', []):
                if output.output_type == 'stream':
                    lines = [x for x in re.split(r'[\r\n]+', output.text) if x.strip() and '|█' not in x and '|░' not in x]
                    if len(lines) > 60:
                        lines = lines[:30] + ['[...]'] + lines[-30:]
                    output.text = '\n'.join(lines).replace(str(REPO), '.') + '\n'
            cell.outputs = [o for o in cell.outputs if o.output_type != 'stream' or o.text.strip()] \
                if 'outputs' in cell else []
            if cell.cell_type == 'markdown':
                del cell['outputs']
    target = FOLDER / f'{path.stem}.ipynb'
    nbf.write(notebook, target)
    return target


def marimo(path):
    """Write the marimo version with ``marimo convert``, or return None if marimo is not installed."""
    program = Path(sys.executable).with_name('marimo')
    program = str(program) if program.exists() else shutil.which('marimo')
    if not program:
        print('marimo is not installed: only the Jupyter version')
        return None
    cells = [c for c in read_cells(path) if c[0] != 'jupyter']
    # The marimo files are in a subdirectory: add that of nbtools.py to the path before importing it.
    find = "__import__('sys').path.insert(0, str(mo.notebook_dir().parent))\nimport nbtools as nb"
    cells = [(kind, argument, text.replace('import nbtools as nb', find) if kind == 'code' else text)
             for kind, argument, text in cells]
    code = [k for k, c in enumerate(cells) if c[0] in ('code', 'marimo')]
    uses = {k: names(cells[k][2]) for k in code}
    everything = set().union(*(uses[k][0] for k in code))
    has_stages = any(c[0] == 'stage' for c in cells)
    notebook, previous = nbf.v4.new_notebook(metadata=KERNEL), 'dap_start'
    notebook.cells.append(nbf.v4.new_code_cell('import marimo as mo'))
    owner, after_stage = {}, False
    for k, (kind, argument, text) in enumerate(cells):
        if kind == 'markdown':
            notebook.cells.append(nbf.v4.new_markdown_cell(text))
            continue
        if kind == 'stage':
            current = f'dap_{argument}'
            body = (f'{current} = run_stage({argument!r}, {previous})\n'
                    f'mo.accordion({{"Code of this stage": mo.md("```python\\n" + stages[{argument!r}][1] + "\\n```")}})')
            notebook.cells.append(nbf.v4.new_code_cell(body))
            previous, after_stage = current, True
            continue
        defined, needed = uses[k]
        later = set().union(*(uses[j][1] - uses[j][0] for j in code if j > k))
        exported = sorted(defined & later)
        for name in exported:
            if name in owner:
                raise ValueError(f'{path.name}: {name!r} is defined in cells {owner[name]} and {k}')
            owner[name] = k
        taken = sorted(n for n in needed - everything if n != 'mo') if has_stages and after_stage else []
        if kind == 'marimo' or (defined <= set(exported) and not taken):
            notebook.cells.append(nbf.v4.new_code_cell(text))
            continue
        lines = [f'def _cell({", ".join(taken)}):', *('    ' + x if x else '' for x in text.split('\n'))]
        if exported:
            lines.append(f'    return {", ".join(exported)}')
        call = f'_cell(*({previous}[name] for name in {taken!r}))' if taken else '_cell()'
        lines.append('')
        lines.append(f'{", ".join(exported)} = {call}' if exported else call)
        if 'plt.' in text:
            lines.append('plt.gcf()')
        notebook.cells.append(nbf.v4.new_code_cell('\n'.join(lines)))
    target = FOLDER / 'marimo' / f'{path.stem.replace("-", "_")}.py'
    target.parent.mkdir(exist_ok=True)
    temporary = target.with_suffix('.ipynb')
    nbf.write(notebook, temporary)
    subprocess.run([program, '--yes', 'convert', str(temporary), '-o', str(target)], check=True, capture_output=True)
    temporary.unlink()
    return target


def main():
    """Build the notebooks given in the command line, or all of them."""
    options = [a for a in sys.argv[1:] if a.startswith('--')]
    chosen = [a for a in sys.argv[1:] if not a.startswith('--')]
    for path in sorted((FOLDER / 'source').glob('*.py')):
        if chosen and path.stem not in chosen:
            continue
        print(jupyter(path, '--execute' in options))
        if '--jupyter-only' not in options:
            print(marimo(path))


if __name__ == '__main__':
    main()
