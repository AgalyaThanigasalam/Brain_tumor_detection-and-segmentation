from flask import Flask, render_template, request, redirect, url_for

app = Flask(__name__)

# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        # simple validation (no errors)
        if email and password:
            return redirect(url_for("dashboard"))

    return render_template("auth/login.html")


# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


# ---------------- RESULT ----------------
@app.route("/result")
def result():
    return render_template("result.html")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
