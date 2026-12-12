import argparse
from base64 import b64decode
from pathlib import Path

from astropy.io import fits


def main(argv=None):
    parser = argparse.ArgumentParser(prog='lvm-dap-info-yaml')
    parser.add_argument('dap_file', metavar='DAP_FILE')
    parser.add_argument('out_yaml', metavar='OUT.yaml', type=Path)
    args = parser.parse_args(argv)

    with fits.open(args.dap_file) as hdus:
        if 'INFO' not in hdus or 'REPLAY' not in hdus['INFO'].header:
            parser.exit(1, f'{parser.prog}: {args.dap_file} has no replay configuration in INFO.\n')
        contents = b64decode(hdus['INFO'].header['REPLAY']).decode('utf-8')
    args.out_yaml.write_text(contents, encoding='utf-8')
    return 0
