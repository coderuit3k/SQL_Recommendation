import logging
import json
import traceback
import pandas as pd
from abc import ABC, abstractmethod
from enum import Enum
from dataclasses import dataclass, field
from typing import Union, Optional, Dict, Any, List
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class DialectType(Enum):
    MYSQL = "mysql"
    POSTGRESQL = "postgresql"
    SQLITE = "sqlite"

config_requirement = {
    DialectType.POSTGRESQL: ["host", "port", "user", "password", "database"],
    DialectType.MYSQL: ["host", "port", "user", "password", "database"],
    DialectType.SQLITE: ["database_path"]
}

@dataclass
class DatabaseInfor:
    dialect_type: DialectType
    config: Dict[str, Any]

    # Validate the config
    def __post_init__(self) -> None:
        requirement = config_requirement.get(self.dialect_type, [])
        missing_key = [key for key in requirement if key not in self.config]

        if missing_key:
            raise ValueError(f"missing config for {self.dialect_type.value.upper()}: {', '.join(missing_key)}")

    @property
    def get_connection_string(self) -> str:
        c = self.config

        if self.dialect_type == DialectType.POSTGRESQL:
            return f"postgresql+psycopg2://{c['user']}:{c['password']}@{c['host']}:{c['port']}/{c['database']}"
        elif self.dialect_type == DialectType.SQLITE:
            return f"sqlite:///{c['database_path']}"
        elif self.dialect_type == DialectType.MYSQL:
            return f"mysql+pymysql://{c['user']}:{c['password']}@{c['host']}:{c['port']}/{c['database']}"

        raise NotImplementedError(f"Not implemented URL for {self.dialect_type}")

class SQLExecutor:
    def __init__(self, connection_string: str) -> None:
        self.connection_string = connection_string
        self.engine = None
        self.conn = None

    def connect_database(self) -> bool:
        success = False
        try:
            self.engine = create_engine(self.connection_string)
            self.conn = self.engine.connect()
            success = True
        except Exception as e:
            logging.error(f"Error connecting to database: {str(e)}")
            traceback.print_exc()
        
        return success

    def execute_query(self, query: str) -> Union[pd.DataFrame, str]:
        result = "Not connected to database"

        if self.conn:
            try:
                result = pd.read_sql(text(query), self.conn)
            except Exception as e:
                result = f"[SQL ERROR] {e}"

        return result

    def close_connection(self) -> None:
        if self.conn:
            self.conn.close()
            self.conn = None
        if self.engine:
            self.engine.dispose()
            self.engine = None