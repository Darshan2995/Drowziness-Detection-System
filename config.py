DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "Darshan12345",
    "database": "system_project"
}

import mysql.connector

def get_db_connection():
    return mysql.connector.connect(**DB_CONFIG)