import os
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler

base_dir = os.path.dirname(os.path.abspath(__file__))
log_dir = os.path.join(base_dir, "logs")
os.makedirs(log_dir, exist_ok=True)
log_file = datetime.now().strftime('%Y-%m-%d.log')
log_file_path = os.path.join(log_dir, log_file)

def get_logger(name: str):
    new_logger = logging.getLogger(name)
    new_logger.setLevel(logging.INFO)

    if not new_logger.handlers:
        file_handler = RotatingFileHandler(log_file_path, maxBytes=5*1024*1024, backupCount=5)
        stream_handler = logging.StreamHandler()

        formatter = logging.Formatter(
            "%(asctime)s %(name)s %(levelname)s %(filename)s:%(lineno)d | %(message)s"
        )
        file_handler.setFormatter(formatter)
        stream_handler.setFormatter(formatter)

        new_logger.addHandler(file_handler)
        new_logger.addHandler(stream_handler)

    return new_logger