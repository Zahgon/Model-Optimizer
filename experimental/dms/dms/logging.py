

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    """Get or create a logger with the specified name and DMS formatting."""
    logger = logging.getLogger(name)

    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] DMS %(name)s [%(levelname)s]: %(message)s")
        )
        logger.addHandler(handler)

    return logger
