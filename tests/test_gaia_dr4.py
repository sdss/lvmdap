"""DR4 query projections and photometry."""
import unittest
from unittest.mock import patch

from astropy.table import Table
import numpy as np

from lvmdap import gaia_live as gaia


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

    def test_cached_cone_accepts_only_a_small_centre_offset(self):
        near = gaia.query(359.9999, 60. + 1. / 3600)
        wanted = gaia.query(0.0001, 60.)
        self.assertTrue(gaia.same_query(near, wanted, 5.))
        self.assertFalse(gaia.same_query(near, wanted))
        self.assertFalse(gaia.same_query(gaia.query(0.0001, 60. + 6. / 3600), wanted, 5.))
        self.assertFalse(gaia.same_query(gaia.query(0.0001, 60., gmax=15.), wanted, 5.))
        self.assertFalse(gaia.same_query(gaia.query(0.0001, 60., radius=0.2), wanted, 5.))
        self.assertFalse(gaia.same_query(None, wanted, 5.))


if __name__ == '__main__':
    unittest.main()
