import mysql.connector
from config import DB_CONFIG

def get_connection():
    return mysql.connector.connect(**DB_CONFIG)

def register_user(username, email, password):
    conn = get_connection()
    cursor = conn.cursor()
    query = "INSERT INTO users (username, email, password) VALUES (%s, %s, %s)"
    cursor.execute(query, (username, email, password))
    conn.commit()
    cursor.close()
    conn.close()

def verify_user(email, password):
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM users WHERE email=%s AND password=%s"
    cursor.execute(query, (email, password))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    return result is not None

def verify_email_exists(email):
    conn = get_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM users WHERE email=%s"
    cursor.execute(query, (email,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    return result is not None

def update_password(email, new_password):
    conn = get_connection()
    cursor = conn.cursor()
    query = "UPDATE users SET password=%s WHERE email=%s"
    cursor.execute(query, (new_password, email))
    conn.commit()
    cursor.close()
    conn.close()
    
def get_username_by_email(email):
    conn = mysql.connector.connect(**DB_CONFIG)
    cursor = conn.cursor()
    query = "SELECT username FROM users WHERE email = %s"
    cursor.execute(query, (email,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    return result[0] if result else None