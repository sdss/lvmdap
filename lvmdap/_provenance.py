"""Resolve the source revision for DAP and record it when building a wheel.

Wheels store the revision selected by the build hook, and source checkouts can report
their current Git revision.
"""

from pathlib import Path
from subprocess import DEVNULL, CalledProcessError, check_output


SOURCE_ROOT = Path(__file__).resolve().parents[1]


def source_git_sha():
    """Read the short Git revision from the source checkout.

    Returns the revision with a dirty marker for staged or unstaged tracked changes, or
    None if unavailable.

    Returns
    -------
    str or None
        Short commit SHA with an optional dirty marker, or None when the Git revision
        cannot be read.
    """
    if not (SOURCE_ROOT / '.git').exists():
        return None
    try:
        sha = check_output(['git', 'rev-parse', '--short', 'HEAD'],
                           cwd=SOURCE_ROOT, stderr=DEVNULL, text=True).strip()
        changes = check_output(
            ['git', '--no-optional-locks', 'status', '--porcelain', '--untracked-files=no'],
            cwd=SOURCE_ROOT, stderr=DEVNULL, text=True)
    except (OSError, CalledProcessError):
        return None
    return f'{sha}-dirty' if changes else sha


def dap_git_sha():
    """Resolve the revision recorded by DAP products.

    Prefers the source checkout, then the wheel's build stamp, and falls back to the
    unknown marker.

    Returns
    -------
    str
        Source revision, packaged build revision or the unknown marker.
    """
    sha = source_git_sha()
    if sha:
        return sha
    try:
        from lvmdap._build_info import DAP_GIT_SHA
    except ModuleNotFoundError:
        return 'unknown'
    return DAP_GIT_SHA


if __name__ == '__main__':
    build_info = Path(__file__).with_name('_build_info.py')
    if (SOURCE_ROOT / '.git').exists() or not build_info.exists():
        build_info.write_text(f'DAP_GIT_SHA = {source_git_sha() or "unknown"!r}\n',
                              encoding='utf-8')
