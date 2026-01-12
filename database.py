import sqlite3
import hashlib
from pathlib import Path

# Database file path - using absolute path for reliability in deployment
DB_FILE = str(Path(__file__).parent.absolute() / "users.db")

def get_connection():
    """Create a database connection"""
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    return conn

def init_database():
    """Initialize the database and create users table if it doesn't exist"""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create default admin user if not exists
    admin_password = hash_password("admin123")
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            ("Admin", admin_password)
        )
        conn.commit()
    except sqlite3.IntegrityError:
        # Admin already exists
        pass
    
    conn.close()

def hash_password(password):
    """Hash a password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    """
    Create a new user
    Returns: (success: bool, message: str)
    """
    if not username or not password:
        return False, "Username and password cannot be empty"
    
    if len(password) < 6:
        return False, "Password must be at least 6 characters"
    
    conn = get_connection()
    cursor = conn.cursor()
    
    try:
        password_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (?, ?)",
            (username, password_hash)
        )
        conn.commit()
        conn.close()
        return True, "Account created successfully!"
    except sqlite3.IntegrityError:
        conn.close()
        return False, "Username already exists"
    except Exception as e:
        conn.close()
        return False, f"Error creating user: {str(e)}"

def verify_user(username, password):
    """
    Verify user credentials
    Returns: (success: bool, message: str)
    """
    if not username or not password:
        return False, "Username and password cannot be empty"
    
    conn = get_connection()
    cursor = conn.cursor()
    
    password_hash = hash_password(password)
    cursor.execute(
        "SELECT username FROM users WHERE username = ? AND password_hash = ?",
        (username, password_hash)
    )
    
    result = cursor.fetchone()
    conn.close()
    
    if result:
        return True, "Login successful!"
    else:
        return False, "Invalid username or password"

def user_exists(username):
    """Check if a username exists"""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT username FROM users WHERE username = ?", (username,))
    result = cursor.fetchone()
    conn.close()
    
    return result is not None

def get_all_users():
    """Get all usernames (for admin purposes)"""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT username, created_at FROM users ORDER BY created_at DESC")
    users = cursor.fetchall()
    conn.close()
    
    return users

# Initialize database when module is imported
init_database()
