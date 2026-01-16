from flask import Flask, render_template, request, redirect, session, flash
from database import register_user, verify_user, verify_email_exists, update_password,get_username_by_email
import smtplib
import random
from email.mime.text import MIMEText
from flask import Flask, render_template, Response
from drowsiness_detection import generate_frames, total_drowsy_time


app = Flask(__name__)
app.secret_key = "your_secret_key"  # Replace with env variable in production

@app.route('/')
def home():
    return redirect('/login')

@app.route('/company_use')
def company_use():
    return render_template('company_use.html')

@app.route('/vehicle_use')
def vehicle_use():
    return render_template('vehicle_use.html')

@app.route('/video_feed_company')
def video_feed_company():
    return Response(generate_frames(mode="company"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route('/video_feed_vehicle')
def video_feed_vehicle():
    return Response(generate_frames(mode="vehicle"),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

# Company webcam feed (duration tracking)
@app.route('/start_company_webcam')
def start_company_webcam():
    return Response(
        generate_frames(mode="company"),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# Vehicle webcam feed (beep alert)
@app.route('/start_vehicle_webcam')
def start_vehicle_webcam():
    return Response(
        generate_frames(mode="vehicle"),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route('/company_webcam_page')
def company_webcam_page():
    return render_template('company_webcam.html')

@app.route('/vehicle_webcam_page')
def vehicle_webcam_page():
    return render_template('vehicle_webcam.html')

# Add this for reports
@app.route('/reports')
def reports():
    return render_template('reports.html')

# Add this for reports
@app.route('/vehicle_reports')
def vehicle_reports():
    return render_template('reports.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']

        if verify_email_exists(email):
            flash("Email already registered", "error")
            return redirect('/register')

        register_user(username, email, password)
        flash("Registration successful! Please log in.", "success")
        return redirect('/login')
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        if verify_user(email, password):
            session['user'] = email
            return redirect('/dashboard')
        else:
            flash("Invalid email or password", "error")
            return redirect('/login')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()  # Clears all session data
    return redirect('/login')  # Redirect to login page


@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect('/login')

    email = session['user']
    username = get_username_by_email(email)

    return render_template('dashboard.html', username=username)

@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        email = request.form['email']
        if verify_email_exists(email):
            otp = str(random.randint(100000, 999999))
            session['otp'] = otp
            session['reset_email'] = email
            send_otp_email(email, otp)
            flash("OTP sent to your email.", "success")
            return redirect('/verify-otp')
        else:
            flash("Email not registered", "error")
            return redirect('/forgot-password')
    return render_template('forgot_password.html')

@app.route('/verify-otp', methods=['GET', 'POST'])
def verify_otp():
    if request.method == 'POST':
        entered_otp = request.form['otp']
        new_password = request.form['new_password']
        if session.get('otp') == entered_otp:
            email = session.get('reset_email')
            update_password(email, new_password)
            session.pop('otp', None)
            session.pop('reset_email', None)
            flash("Password reset successful!", "success")
            return redirect('/login')
        else:
            flash("Invalid OTP", "error")
            return redirect('/verify-otp')
    return render_template('verify_otp.html')

def send_otp_email(to_email, otp):
    from_email = 'salunkhedarshan443@gmail.com'
    from_pass = 'swgj strj glcc cdfx'  # ❗ Use env variable instead in production
    subject = "Password Reset OTP"
    body = f"Your OTP to reset password is: {otp}"

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = from_email
    msg['To'] = to_email

    try:
        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(from_email, from_pass)
        server.sendmail(from_email, to_email, msg.as_string())
        server.quit()
        print("OTP sent!")
    except Exception as e:
        print("Error sending email:", e)
        
        

if __name__ == '__main__':
    app.run(debug=True)
