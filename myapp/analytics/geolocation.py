"""Resolve approximate visitor location using an optional local MaxMind database."""
from ipaddress import ip_address
import logging
import maxminddb

logger = logging.getLogger(__name__)


class GeoLocator:
    def __init__(self, database_path):
        self.reader = None
        if database_path:
            try:
                self.reader = maxminddb.open_database(database_path)
            except (OSError, maxminddb.InvalidDatabaseError):
                logger.warning("Could not open the configured GeoIP database.")

    def lookup(self, address):
        try:
            if not self.reader or not ip_address(address).is_global:
                return None
            record = self.reader.get(address)
            if not record:
                return None
            country = record.get("country", {}).get("names", {}).get("en")
            city = record.get("city", {}).get("names", {}).get("en")
            if not country and not city:
                return None
            return {"country": country, "city": city}
        except (ValueError, TypeError, OSError, maxminddb.InvalidDatabaseError):
            logger.warning("Could not look up a visitor location.")
            return None
