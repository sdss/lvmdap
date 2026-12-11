"""DR4 query projections and the prefetch-only XP selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.table import Table
import numpy as np

from lvmdap import gaia_live as gaia
from lvmdap import gaia_xp_bulk as bulk


class GaiaDR4Tests(unittest.TestCase):
    def test_split_catalog_keeps_int64_ids_and_native_dr4_feh(self):
        ids = np.array([1840000000000000001, 1840000000000000002], dtype=np.int64)
        cone = Table({name: ids if name == 'source_id' else
                      ['NOT_AVAILABLE'] * 2 if name == 'phot_variable_flag' else
                      [0., 0.] for name in gaia.CONE_COLUMNS})

        def tap(archive, adql, timeout):
            if 'gaia_source' in adql:
                return cone.copy()
            for name, columns in gaia.PARAMETERS.items():
                if f'gaiadr4.{name} ' in adql:
                    return Table({'source_id': ids[1:], **{
                        column: ['000'] if column == 'flags_gspspec' else [1.]
                        for column in columns}})
            self.fail(adql)

        with patch.object(gaia, 'tap', side_effect=tap) as transport:
            result = gaia.split_catalog(gaia.ARCHIVE, gaia.query(1., 2.), 300)
        self.assertEqual(transport.call_count, 1 + len(gaia.PARAMETERS))
        self.assertFalse(any('JOIN' in call.args[1] for call in transport.call_args_list))
        np.testing.assert_array_equal(result['source_id'], ids)
        np.testing.assert_array_equal(result['has_xp_continuous'], [False, True])
        np.testing.assert_array_equal(result['non_single_star'], [0, 1])
        np.testing.assert_array_equal(result['feh_gspspec'], [np.nan, 1.])

    def test_gspc_fallback_sets_red_band_and_source(self):
        rows = gaia.empty_rows()
        values = {key: 0. for key in rows.colnames}
        values.update(source_id=42, flags_gspspec=b'', phot_variable_flag=b'',
                      r_jkc_flux=4e-17)
        rows.add_row(values)
        gaia.predict(rows, gaia.empty_xp())
        self.assertEqual(rows['flux_source'][0], 'GSPC')
        self.assertAlmostEqual(rows['F6000_6800'][0], 40.)

    def test_bulk_region_code_and_selected_parquet_groups(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('PyArrow is installed with GaiaXPy on Python >=3.11')
        pixel = 5 * 4**12 + 1 * 4**11 + 2 * 4**10 + 3 * 4**9 + 2 * 4**8
        self.assertTrue(bulk.region_code(pixel * 34359738368).startswith('51232'))
        with TemporaryDirectory() as directory:
            p = Path(directory)/'synthetic.parquet'
            pq.write_table(pa.table({'source_id': np.array([1, 2, 4, 5, 7, 9], dtype=np.int64)}),
                           p, row_group_size=2)
            metadata = pq.read_metadata(p)
        self.assertEqual(list(bulk.groups_for_ids(metadata, 0, np.array([4, 8]))), [1, 2])


if __name__ == '__main__':
    unittest.main()
