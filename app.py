
import os
import uuid
import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory, redirect, url_for, flash, session
from flask_cors import CORS
from flask_login import login_user, logout_user, login_required, current_user
import torch

from colorizer_engine import colorize_image
from auth import login_manager, authenticate_user, create_user, User, generate_captcha, verify_captcha
from database import get_db_connection

app = Flask(__name__)
app.secret_key = os.urandom(24)
CORS(app)

login_manager.init_app(app)
login_manager.login_view = 'login'

UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
CHECKPOINT_PATH = 'checkpoints/checkpoint_epoch_100.pth'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Database initialization happens in auth.py


@app.route('/')
def landing():
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        captcha = request.form.get('captcha')
        
        if not verify_captcha(captcha):
            return render_template('login.html', error="Invalid CAPTCHA", captcha_question=generate_captcha())
            
        success, user_or_error = authenticate_user(email, password)
        if success:
            login_user(user_or_error, remember=request.form.get('remember'))
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error=user_or_error, captcha_question=generate_captcha())
            
    return render_template('login.html', captcha_question=generate_captcha())

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')
        captcha = request.form.get('captcha')
        
        if password != confirm_password:
            return render_template('signup.html', error="Passwords do not match", captcha_question=generate_captcha())
            
        if not verify_captcha(captcha):
            return render_template('signup.html', error="Invalid CAPTCHA", captcha_question=generate_captcha())
            
        success, user_or_error = create_user(email, name, password)
        if success:
            login_user(user_or_error)
            return redirect(url_for('dashboard'))
        else:
            return render_template('signup.html', error=user_or_error, captcha_question=generate_captcha())
            
    return render_template('signup.html', captcha_question=generate_captcha())

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('landing'))

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
        
        # Fetch status for dashboard
        cursor.execute('''
            SELECT COUNT(*) as total, 
                   AVG(processing_time) as avg_time,
                   AVG(quality_score) as avg_quality
            FROM history WHERE user_id = ? AND status = 'success'
        ''', (current_user.id,))
        stats_row = cursor.fetchone()
        
        # Calculate success rate
        cursor.execute('SELECT COUNT(*) FROM history WHERE user_id = ?', (current_user.id,))
        total_attempts = cursor.fetchone()[0]
        
        success_rate = 100
        if total_attempts > 0:
            success_rate = round((stats_row['total'] / total_attempts) * 100, 1)

        stats = {
            "total": stats_row['total'] or 0,
            "success_rate": success_rate,
            "avg_processing_time": round(stats_row['avg_time'] or 0, 2),
            "avg_quality": round(stats_row['avg_quality'] or 0, 1)
        }
        
        billing = {
            "plan": current_user.plan,
            "credits": current_user.credits,
            "credits_percentage": min(100, int((current_user.credits / 1000) * 100)) if current_user.plan == 'FREE' else 100,
            "next_billing": "N/A"
        }
        
        # Fetch history
        cursor.execute('''
            SELECT *, 
                   strftime('%b %d, %Y', timestamp) as date,
                   strftime('%H:%M %p', timestamp) as time
            FROM history 
            WHERE user_id = ? 
            ORDER BY timestamp DESC
        ''', (current_user.id,))
        history = [dict(row) for row in cursor.fetchall()]
        
    finally:
        conn.close()

    return render_template('dashboard.html', 
                           user=current_user, 
                           stats=stats, 
                           billing=billing, 
                           history=history)

@app.route('/colorizer')
@login_required
def colorizer():
    return render_template('index.html', user=current_user)

@app.route('/upload', methods=['POST'])
@login_required
def upload_file():
    # Support both 'file' (from JS) and 'image' (from HTML name)
    file = request.files.get('file') or request.files.get('image')
    
    if not file:
        return jsonify({'error': 'No image provided'}), 400
    
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    file_ext = os.path.splitext(file.filename)[1]
    unique_id = str(uuid.uuid4())
    input_filename = f"{unique_id}_input{file_ext}"
    output_filename = f"{unique_id}_output.jpg"
    
    input_path = os.path.join(UPLOAD_FOLDER, input_filename)
    output_path = os.path.join(RESULT_FOLDER, output_filename)
    
    file.save(input_path)
    
    try:
        checkpoints = [os.path.join('checkpoints', f) for f in os.listdir('checkpoints') if f.endswith('.pth')]
        if not checkpoints:
            return jsonify({'error': 'Model checkpoint not found. Please train the model first.'}), 500
        checkpoints.sort(key=os.path.getmtime)
        current_checkpoint = checkpoints[-1]

        start_time = datetime.datetime.now()
        colorize_image(input_path, current_checkpoint, output_path)
        end_time = datetime.datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        # Save to database
        conn = get_db_connection()
        try:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO history (user_id, original_filename, filename, width, height, processing_time, quality_score, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (current_user.id, file.filename, output_filename, 256, 256, round(processing_time, 2), 92.5, 'success'))
            
            # Deduct credits
            cursor.execute('UPDATE users SET credits = credits - 1 WHERE id = ? AND credits > 0', (current_user.id,))
            conn.commit()
        finally:
            conn.close()

        
        return jsonify({
            'input_url': f'/static/uploads/{input_filename}',
            'output_url': f'/static/results/{output_filename}',
            'filename': output_filename,
            'processing_time': f"{round(processing_time, 2)}s",
            'quality_score': "92.5",
            'dimensions': "256x256"
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
