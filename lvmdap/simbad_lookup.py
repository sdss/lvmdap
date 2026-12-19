"""SIMBAD redshift queries with mirror failover."""

from functools import partial

from astroquery.exceptions import RemoteServiceError, TimeoutError as QueryTimeout
from astroquery.simbad import Simbad, conf
from pyvo.dal.exceptions import DALFormatError, DALQueryError, DALServiceError
from requests.exceptions import RequestException


def simbad_redshift_query(method, *args, **kwargs):
    """Run a SIMBAD lookup, starting with the configured mirror.

    The caller supplies the existing SIMBAD method name and its arguments.
    A successful result, including an empty catalogue, ends the search.
    """
    servers = tuple(dict.fromkeys((conf.server, *conf.servers_list)))
    for server in servers:
        client = Simbad()
        client.server = server
        with client._session as session:
            session.request = partial(session.request, timeout=(5, 30))
            try:
                client.add_votable_fields('rvz_redshift')
                return getattr(client, method)(*args, **kwargs)
            except (DALFormatError, DALQueryError, DALServiceError, QueryTimeout,
                    RemoteServiceError, RequestException) as exc:
                last_error = exc
    raise DALServiceError(f'SIMBAD lookup failed on {", ".join(servers)}: {last_error}') from last_error
