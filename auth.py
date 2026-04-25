"""
Authentication Module for Image Colorization App
Handles user registration, login, and session management with CAPTCHA
"""

import os
import re
import random
import string
import sqlite3
import hashlib
from datetime import datetime, timedelta
from functools import wraps
from flask import session, redirect, url_for, request
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import LoginManager, UserMixin, login_user, logout_user, current_user
from database import get_db_connection

# Login manager instance
login_manager = LoginManager()


class User(UserMixin):
    """User model for Flask-Login"""
    
    def __init__(self, id, email, name, created_at=None, credits=100, plan='FREE'):
        self.id = id
        self.email = email
        self.name = name
        self.created_at = created_at
        self.credits = credits
        self.plan = plan
    
    @staticmethod
    def get(user_id):
        """Get user by ID"""
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM users WHERE id = ?', (user_id,))
            row = cursor.fetchone()
        finally:
            conn.close()
        
        if row:
            return User(
                id=row['id'],
                email=row['email'],
                name=row['name'],
                created_at=row['created_at'],
                credits=row['credits'],
                plan=row['plan']
            )
        return None
    
    @staticmethod
    def get_by_email(email):
        """Get user by email"""
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM users WHERE email = ?', (email.lower(),))
            row = cursor.fetchone()
        finally:
            conn.close()
        
        if row:
            return User(
                id=row['id'],
                email=row['email'],
                name=row['name'],
                created_at=row['created_at'],
                credits=row['credits'],
                plan=row['plan']
            )
        return None


@login_manager.user_loader
def load_user(user_id):
    """Load user callback for Flask-Login"""
    return User.get(user_id)


def init_db():
    """Initialize the users and login attempts tables"""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        # Users table (redundant if database.py is used but safe)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                credits INTEGER DEFAULT 100,
                plan TEXT DEFAULT 'FREE'
            )
        ''')
        
        # Create login attempts table for rate limiting
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS login_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ip_address TEXT NOT NULL,
                email TEXT,
                attempted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                success INTEGER DEFAULT 0
            )
        ''')
        conn.commit()
    finally:
        conn.close()


# ============== CAPTCHA SYSTEM ==============

def generate_captcha():
    """Generate a simple math CAPTCHA"""
    num1 = random.randint(1, 20)
    num2 = random.randint(1, 20)
    operators = ['+', '-', '×']
    operator = random.choice(operators)
    
    if operator == '+':
        answer = num1 + num2
        question = f"{num1} + {num2}"
    elif operator == '-':
        # Ensure positive result
        if num1 < num2:
            num1, num2 = num2, num1
        answer = num1 - num2
        question = f"{num1} - {num2}"
    else:  # multiplication
        num1 = random.randint(1, 10)
        num2 = random.randint(1, 10)
        answer = num1 * num2
        question = f"{num1} × {num2}"
    
    # Store answer in session
    session['captcha_answer'] = str(answer)
    session['captcha_timestamp'] = datetime.now().isoformat()
    
    return question


def verify_captcha(user_answer):
    """Verify CAPTCHA answer"""
    if 'captcha_answer' not in session:
        return False
    
    # Check if CAPTCHA has expired (5 minutes)
    if 'captcha_timestamp' in session:
        try:
            timestamp = datetime.fromisoformat(session['captcha_timestamp'])
            if datetime.now() - timestamp > timedelta(minutes=5):
                return False
        except:
            return False
    
    correct_answer = session.get('captcha_answer', '')
    is_correct = str(user_answer).strip() == correct_answer
    
    # Clear CAPTCHA after verification attempt
    session.pop('captcha_answer', None)
    session.pop('captcha_timestamp', None)
    
    return is_correct


# ============== VALIDATION ==============

def validate_email(email):
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None


def validate_password(password):
    """
    Validate password strength
    Returns tuple: (is_valid, error_message)
    """
    if len(password) < 8:
        return False, "Password must be at least 8 characters long"
    
    if not re.search(r'[A-Z]', password):
        return False, "Password must contain at least one uppercase letter"
    
    if not re.search(r'[a-z]', password):
        return False, "Password must contain at least one lowercase letter"
    
    if not re.search(r'\d', password):
        return False, "Password must contain at least one number"
    
    return True, None


def get_password_strength(password):
    """Get password strength score (0-100)"""
    score = 0
    
    # Length score
    length = len(password)
    if length >= 8:
        score += 20
    if length >= 12:
        score += 10
    if length >= 16:
        score += 10
    
    # Character variety
    if re.search(r'[a-z]', password):
        score += 15
    if re.search(r'[A-Z]', password):
        score += 15
    if re.search(r'\d', password):
        score += 15
    if re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
        score += 15
    
    return min(score, 100)


# ============== RATE LIMITING ==============

def check_rate_limit(ip_address, max_attempts=5, window_minutes=15):
    """
    Check if IP has exceeded login attempt limit
    Returns tuple: (is_allowed, remaining_attempts, lockout_minutes)
    """
    conn = get_db_connection()
    window_start = (datetime.now() - timedelta(minutes=window_minutes)).strftime('%Y-%m-%d %H:%M:%S')
    
    try:
        cursor = conn.cursor()
        cursor.execute('''
            SELECT COUNT(*) FROM login_attempts 
            WHERE ip_address = ? AND attempted_at > ? AND success = 0
        ''', (ip_address, window_start))
        
        failed_attempts = cursor.fetchone()[0]
    finally:
        conn.close()
    
    remaining = max(0, max_attempts - failed_attempts)
    
    if failed_attempts >= max_attempts:
        return False, 0, window_minutes
    
    return True, remaining, 0


def log_login_attempt(ip_address, email, success):
    """Log a login attempt"""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO login_attempts (ip_address, email, success)
            VALUES (?, ?, ?)
        ''', (ip_address, email, 1 if success else 0))
        conn.commit()
    finally:
        conn.close()


def clear_failed_attempts(ip_address):
    """Clear failed login attempts for an IP after successful login"""
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('''
            DELETE FROM login_attempts WHERE ip_address = ? AND success = 0
        ''', (ip_address,))
        conn.commit()
    finally:
        conn.close()


# ============== USER OPERATIONS ==============

def create_user(email, name, password):
    """
    Create a new user
    Returns tuple: (success, user_or_error_message)
    """
    email = email.lower().strip()
    name = name.strip()
    
    # Validate email
    if not validate_email(email):
        return False, "Invalid email format"
    
    # Validate password
    is_valid, error = validate_password(password)
    if not is_valid:
        return False, error
    
    # Check if email already exists
    if User.get_by_email(email):
        return False, "Email already registered"
    
    # Hash password
    password_hash = generate_password_hash(password, method='pbkdf2:sha256', salt_length=16)
    
    try:
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO users (email, name, password_hash)
                VALUES (?, ?, ?)
            ''', (email, name, password_hash))
            user_id = cursor.lastrowid
            conn.commit()
        finally:
            conn.close()
        
        return True, User(id=user_id, email=email, name=name)
    
    except sqlite3.IntegrityError:
        return False, "Email already registered"
    except Exception as e:
        return False, str(e)


def authenticate_user(email, password):
    """
    Authenticate a user
    Returns tuple: (success, user_or_error_message)
    """
    email = email.lower().strip()
    
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM users WHERE email = ?', (email,))
        row = cursor.fetchone()
    finally:
        conn.close()
    
    if not row:
        return False, "Invalid email or password"
    
    if not check_password_hash(row['password_hash'], password):
        return False, "Invalid email or password"
    
    user = User(
        id=row['id'],
        email=row['email'],
        name=row['name'],
        created_at=row['created_at'],
        credits=row['credits'],
        plan=row['plan']
    )
    
    return True, user


# Initialize database on module import
init_db()
