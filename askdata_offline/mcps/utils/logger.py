
import logging
import logging.handlers
import os
import socket
logger = logging.getLogger()

logger.setLevel(logging.INFO)
consoleFormatter = logging.Formatter(
    "%(asctime)s - %(module)s - %(funcName)s - line:%(lineno)d - %(levelname)s - %(message)s"
)

to_console = logging.StreamHandler()
to_console.setFormatter(consoleFormatter)
logger.addHandler(to_console)


# 输出到文件中
log_dir = os.getenv("LOG_DIR",".")
server_name = os.getenv("SERVER_NAME","fastapi-sdb-ask-table")
ip = socket.gethostbyname(socket.gethostname())
log_file_path = f"{log_dir}/{server_name}/{ip}.log"
print("log_file_path",log_file_path)
if not os.path.exists(f"{log_dir}/{server_name}"):
    os.makedirs(f"{log_dir}/{server_name}")
to_file = logging.handlers.RotatingFileHandler(log_file_path,mode="a",maxBytes = 1000*1024, backupCount = 3)   
fileFormatter = logging.Formatter(
    "%(asctime)s - %(module)s - %(funcName)s - line:%(lineno)d - %(levelname)s - %(message)s"
)
to_file.setFormatter(fileFormatter)


logger.addHandler(to_file)