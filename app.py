import json
import os
import sqlite3
import urllib.parse
import urllib.request
import uuid
from dotenv import load_dotenv
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash
from pypdf import PdfReader
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "nova-secret-key-change-me")

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
MODEL = "gemini-3.5-flash-lite"
DB_FILE = "chat_agent.db"

# --- 1. SQLite Database (Users + Private Chats & Notes) ---
def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conv_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tools_used TEXT DEFAULT '[]',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                content TEXT NOT NULL
            )
        """)

init_db()

# --- 2. Four Zero-Key Agent Tools ---
def calculate(expression: str) -> str:
    """Evaluates exact math expressions like '(1450 * 18) / 12 + 375'."""
    allowed = set("0123456789+-*/(). %")
    if not all(c in allowed for c in expression):
        return "Invalid characters in expression."
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Math error: {e}"

def manage_notes(action: str, text: str = "") -> str:
    """Saves, lists, or clears permanent study notes and reminders for the logged-in user.
    Args:
        action: One of 'add', 'list', or 'clear'.
        text: The note content (required when action is 'add').
    """
    uid = session.get("user_id")
    with get_db() as conn:
        if action == "add" and text:
            conn.execute("INSERT INTO notes (user_id, content) VALUES (?, ?)", (uid, text))
            return f"Saved permanently: '{text}'."
        elif action == "list":
            rows = conn.execute(
                "SELECT content FROM notes WHERE user_id = ? ORDER BY id ASC", (uid,)
            ).fetchall()
            if not rows:
                return "No notes saved yet."
            return "Saved notes:\n" + "\n".join(f"- {r['content']}" for r in rows)
        elif action == "clear":
            conn.execute("DELETE FROM notes WHERE user_id = ?", (uid,))
            return "All notes cleared."
    return "Unknown action."

def search_wikipedia(topic: str) -> str:
    """Fetches a concise factual summary from Wikipedia for study or general topics."""
    try:
        slug = urllib.parse.quote(topic.strip().replace(" ", "_"))
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}"
        req = urllib.request.Request(url, headers={"User-Agent": "CosmicAgentBot/1.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode())
            return f"{data.get('title', topic)}: {data.get('extract', 'No summary found.')}"
    except Exception:
        return f"Could not find a direct Wikipedia page for '{topic}'."

def get_weather(city: str) -> str:
    """Gets current live temperature and wind speed for any city using Open-Meteo."""
    try:
        q = urllib.parse.quote(city.strip())
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={q}&count=1"
        with urllib.request.urlopen(geo_url, timeout=6) as resp:
            geo = json.loads(resp.read().decode())
        if not geo.get("results"):
            return f"City '{city}' not found."

        loc = geo["results"][0]
        w_url = (
            f"https://api.open-meteo.com/v1/forecast?"
            f"latitude={loc['latitude']}&longitude={loc['longitude']}¤t_weather=true"
        )
        with urllib.request.urlopen(w_url, timeout=6) as resp:
            w = json.loads(resp.read().decode())["current_weather"]
        return f"{loc['name']}, {loc.get('country', '')}: {w['temperature']}°C, wind {w['windspeed']} km/h."
    except Exception as e:
        return f"Weather lookup failed: {e}"

TOOLS = [calculate, manage_notes, search_wikipedia, get_weather]
TOOL_MAP = {fn.__name__: fn for fn in TOOLS}

SYSTEM_PROMPT = (
    "You are Nova, a friendly, clear Agentic AI assistant that helps with studies, coding, "
    "and general questions. Answer clearly and concisely. Use your tools whenever exact math, "
    "saving/listing notes, live weather, or Wikipedia verification is helpful."
)

# --- 3. Auth Routes ---
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db() as conn:
            user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("index"))
        return render_template("login.html", error="Invalid username or password.")
    return render_template("login.html")

@app.route("/register", methods=["POST"])
def register():
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    if not username or not password:
        return render_template("login.html", error="Please fill in both fields.")
    try:
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, generate_password_hash(password))
            )
            session["user_id"] = cur.lastrowid
            session["username"] = username
        return redirect(url_for("index"))
    except sqlite3.IntegrityError:
        return render_template("login.html", error="Username already taken.")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

# --- 4. Chat Routes ---
@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("index.html", username=session.get("username"))

@app.route("/conversations", methods=["GET"])
def list_conversations():
    if "user_id" not in session:
        return jsonify([]), 401
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, title FROM conversations WHERE user_id = ? ORDER BY created_at DESC",
            (session["user_id"],)
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/conversations/<conv_id>", methods=["GET"])
def get_conversation(conv_id):
    if "user_id" not in session:
        return jsonify([]), 401
    with get_db() as conn:
        rows = conn.execute(
            "SELECT role, content, tools_used FROM messages WHERE conv_id = ? ORDER BY id ASC",
            (conv_id,)
        ).fetchall()
    return jsonify([
        {"role": r["role"], "content": r["content"], "tools_used": json.loads(r["tools_used"])}
        for r in rows
    ])

@app.route("/conversations/<conv_id>", methods=["DELETE"])
def delete_conversation(conv_id):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    with get_db() as conn:
        conn.execute("DELETE FROM messages WHERE conv_id = ?", (conv_id,))
        conn.execute("DELETE FROM conversations WHERE id = ? AND user_id = ?", (conv_id, session["user_id"]))
    return jsonify({"status": "deleted"})

# --- 5. Study Notes Studio Routes ---
@app.route("/notes", methods=["GET"])
def get_notes():
    if "user_id" not in session:
        return jsonify([]), 401
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, content FROM notes WHERE user_id = ? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/notes/<int:note_id>", methods=["DELETE"])
def delete_note(note_id):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    with get_db() as conn:
        conn.execute(
            "DELETE FROM notes WHERE id = ? AND user_id = ?",
            (note_id, session["user_id"])
        )
    return jsonify({"status": "deleted"})

@app.route("/notes/upload", methods=["POST"])
def upload_note():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "No file selected."}), 400

    filename = file.filename.lower()
    try:
        if filename.endswith(".pdf"):
            reader = PdfReader(file)
            text = "\n".join((page.extract_text() or "") for page in reader.pages).strip()
        elif filename.endswith((".txt", ".md")):
            text = file.read().decode("utf-8", errors="ignore").strip()
        else:
            return jsonify({"error": "Only .txt, .md, and .pdf files are supported."}), 400

        if not text:
            return jsonify({"error": "Could not extract any text from this file."}), 400

        content = f"[{file.filename}]\n{text[:15000]}"
        with get_db() as conn:
            conn.execute("INSERT INTO notes (user_id, content) VALUES (?, ?)", (session["user_id"], content))
        return jsonify({"status": "uploaded"})
    except Exception as e:
        return jsonify({"error": f"Upload failed: {e}"}), 500

@app.route("/notes/ai-create", methods=["POST"])
def ai_create_note():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    topic = request.json.get("topic", "").strip()
    if not topic:
        return jsonify({"error": "Please enter a topic."}), 400

    prompt = (
        f"Create clear, well-structured, concise study notes on: '{topic}'. "
        "Include key definitions, main points, and one short example."
    )
    response = client.models.generate_content(model=MODEL, contents=prompt)
    note_text = f"[AI Note: {topic}]\n{response.text.strip()}"

    with get_db() as conn:
        conn.execute("INSERT INTO notes (user_id, content) VALUES (?, ?)", (session["user_id"], note_text))
    return jsonify({"status": "created"})

@app.route("/notes/<int:note_id>/summarize", methods=["POST"])
def summarize_note(note_id):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401

    with get_db() as conn:
        row = conn.execute(
            "SELECT content FROM notes WHERE id = ? AND user_id = ?",
            (note_id, session["user_id"])
        ).fetchone()

    if not row:
        return jsonify({"error": "Note not found."}), 404

    prompt = f"Summarize the following study note into 3–5 clear, concise bullet points:\n\n{row['content']}"
    response = client.models.generate_content(model=MODEL, contents=prompt)
    return jsonify({"summary": response.text.strip()})

# --- 6. Agentic Chat Endpoint ---
@app.route("/chat", methods=["POST"])
def handle_chat():
    if "user_id" not in session:
        return jsonify({"error": "Please log in first."}), 401

    data = request.json
    user_message = data.get("message", "").strip()
    conv_id = data.get("conv_id")

    if not user_message:
        return jsonify({"error": "Empty message"}), 400

    with get_db() as conn:
        if not conv_id:
            conv_id = str(uuid.uuid4())
            title = user_message[:32] + ("..." if len(user_message) > 32 else "")
            conn.execute(
                "INSERT INTO conversations (id, user_id, title) VALUES (?, ?, ?)",
                (conv_id, session["user_id"], title)
            )

        conn.execute(
            "INSERT INTO messages (conv_id, role, content) VALUES (?, 'user', ?)",
            (conv_id, user_message)
        )

        rows = conn.execute(
    "SELECT role, content FROM messages WHERE conv_id = ? ORDER BY id DESC LIMIT 6",
    (conv_id,)
).fetchall()

    contents = [
        types.Content(
            role="user" if r["role"] == "user" else "model",
            parts=[types.Part.from_text(text=r["content"])]
        )
        for r in reversed(rows)
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=TOOLS,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        max_output_tokens=500,
    )
    tools_used = []
    final_reply = "I reached my step limit before finishing."

    for _ in range(4):
        response = client.models.generate_content(model=MODEL, contents=contents, config=config)

        if not response.function_calls:
            final_reply = response.text or "Done."
            break

        contents.append(response.candidates[0].content)
        tool_parts = []
        for call in response.function_calls:
            fn_name = call.name
            fn_args = dict(call.args)
            tools_used.append(f"{fn_name}({fn_args})")

            fn = TOOL_MAP.get(fn_name)
            result = fn(**fn_args) if fn else "Unknown tool"
            tool_parts.append(
                types.Part.from_function_response(name=fn_name, response={"result": str(result)})
            )

        contents.append(types.Content(role="user", parts=tool_parts))

    with get_db() as conn:
        conn.execute(
            "INSERT INTO messages (conv_id, role, content, tools_used) VALUES (?, 'assistant', ?, ?)",
            (conv_id, final_reply, json.dumps(tools_used))
        )

    return jsonify({"reply": final_reply, "conv_id": conv_id, "tools_used": tools_used})

if __name__ == "__main__":
    app.run(debug=True, port=5000)