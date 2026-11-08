"""Terminal progress reporting for training, without changing training results."""
import contextlib
import logging
import sys
import time

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

logger = logging.getLogger(__name__)


class Progress:
    def __init__(self, label, total, *, stream=None):
        self.label, self.total, self.count = label, total, 0
        self.stream = stream if stream is not None else sys.stderr
        self.bar = None
        self.redirect = contextlib.nullcontext()

    def __enter__(self):
        if self.stream.isatty():
            self.redirect = logging_redirect_tqdm(
                loggers=[logging.getLogger(), logging.getLogger("optuna")]
            )
            self.redirect.__enter__()
            self.bar = tqdm(total=self.total, desc=self.label, file=self.stream, leave=True)
        else:
            logger.info('%s: 0/%s', self.label, self.total)
        return self

    def update(self):
        self.count += 1
        if self.bar is not None:
            self.bar.update(1)
        else:
            logger.info('%s: %s/%s', self.label, self.count, self.total)

    def __exit__(self, exc_type, exc, tb):
        if self.bar is not None:
            self.bar.close()
        return self.redirect.__exit__(exc_type, exc, tb)


@contextlib.contextmanager
def training_stage(model, mode, stage):
    start = time.monotonic()
    logger.info('[%s | %s] %s: start', model, mode, stage)
    try:
        yield
    except BaseException:
        logger.exception('[%s | %s] %s: failed after %.1fs', model, mode, stage, time.monotonic() - start)
        raise
    else:
        logger.info('[%s | %s] %s: complete in %.1fs', model, mode, stage, time.monotonic() - start)
