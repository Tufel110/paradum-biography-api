from flask import Flask, request, jsonify, make_response
from flask_cors import CORS
import os, requests, re, json, time, hashlib
from typing import Optional

app = Flask(__name__)
CORS(app)

# === CONFIG ===
API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_BASE_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "4096"))
TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.7"))
CONTINUE_TRIES = 2
TIMEOUT = 60
CACHE_FILE = "bio_cache.json"

# Rate limiting config
MAX_RETRIES = 5
BASE_DELAY = 2
MAX_DELAY = 60
BACKOFF_MULTIPLIER = 2


# === CACHE MANAGEMENT ===
def load_cache():
    """Load biography cache from file"""
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}
    return {}


def save_cache(cache):
    """Save biography cache to file"""
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Warning: Could not save cache: {e}")


def get_cache_key(name: str, image_url: Optional[str] = None) -> str:
    """Generate unique cache key for name and image combination"""
    key_data = f"{name.lower().strip()}_{image_url or ''}"
    return hashlib.md5(key_data.encode()).hexdigest()


# === PROMPTS ===
def build_first_prompt(name: str, image_url: Optional[str]) -> str:
    image_snippet = (
        f'<img class="portrait" src="{image_url}" alt="{name}" loading="lazy" />'
        if image_url else "")
    return f"""You are Paradum AI, a premium biography writer. Generate a COMPLETE, visually structured Biography HTML for {name}.

Return ONLY the HTML article structure below. Fill ALL sections with accurate information. Use "—" for unknown data. NO markdown, NO explanations, NO extra text.

<article class="bio">
  <header class="hero">
    {image_snippet}
    <h1 class="title">{name} - Complete Biography & Life Story</h1>
    <p class="meta">Discover the life, career, and achievements of {name}. Complete biography with personal details, family background, career journey, and interesting facts.</p>
  </header>

  <section class="summary">
    <p>Write an engaging 3-4 line introduction about {name}, highlighting their main profession and key achievements.</p>
  </section>

  <section class="details grid">
    <div class="card">
      <h2>Personal Details</h2>
      <ul class="kv">
        <li><b>Full Name:</b> [Full legal name]</li>
        <li><b>Nickname:</b> [Popular nicknames or —]</li>
        <li><b>Date of Birth:</b> [DD Month YYYY or —]</li>
        <li><b>Age:</b> [Current age or —]</li>
        <li><b>Birthplace:</b> [City, State/Country or —]</li>
        <li><b>Hometown:</b> [Where they grew up or —]</li>
        <li><b>Nationality:</b> [Nationality]</li>
        <li><b>Religion:</b> [Religion or —]</li>
        <li><b>Profession:</b> [Main profession/occupation]</li>
      </ul>
    </div>

    <div class="card">
      <h2>Physical Stats</h2>
      <ul class="kv">
        <li><b>Height:</b> [Height in feet/cm or —]</li>
        <li><b>Weight:</b> [Weight or —]</li>
        <li><b>Eye Color:</b> [Eye color or —]</li>
        <li><b>Hair Color:</b> [Hair color or —]</li>
        <li><b>Skin Tone:</b> [Skin tone or —]</li>
        <li><b>Tattoos:</b> [Any tattoos or No known tattoos]</li>
      </ul>
    </div>

    <div class="card">
      <h2>Education</h2>
      <p>Provide details about educational background, schools, colleges, degrees, and academic achievements. If unknown, write "Educational details not publicly available."</p>
    </div>

    <div class="card">
      <h2>Family & Relationships</h2>
      <ul class="kv">
        <li><b>Father:</b> [Father's name or —]</li>
        <li><b>Mother:</b> [Mother's name or —]</li>
        <li><b>Siblings:</b> [Number and names or —]</li>
        <li><b>Relationship Status:</b> [Current status]</li>
        <li><b>Spouse/Partner:</b> [Name or —]</li>
        <li><b>Children:</b> [Number and names or —]</li>
      </ul>
    </div>

    <div class="card">
      <h2>Favorites</h2>
      <ul class="kv">
        <li><b>Food:</b> [Favorite food or —]</li>
        <li><b>Actor:</b> [Favorite actor or —]</li>
        <li><b>Actress:</b> [Favorite actress or —]</li>
        <li><b>Color:</b> [Favorite color or —]</li>
        <li><b>Place:</b> [Favorite place/destination or —]</li>
        <li><b>Hobbies:</b> [Main hobbies and interests or —]</li>
        <li><b>Inspiration:</b> [Role model/inspiration or —]</li>
      </ul>
    </div>

    <div class="card">
      <h2>Social Media</h2>
      <ul class="links">
        <li>Instagram: [Handle or Not Available]</li>
        <li>Twitter/X: [Handle or Not Available]</li>
        <li>Facebook: [Page name or Not Available]</li>
        <li>YouTube: [Channel name or No official channel]</li>
      </ul>
    </div>

    <div class="card">
      <h2>Net Worth</h2>
      <ul class="kv">
        <li><b>Approx. in INR:</b> [Amount in crores or —]</li>
        <li><b>Approx. in USD:</b> [Amount in millions or —]</li>
        <li><i>Note: Estimates vary by sources and year.</i></li>
      </ul>
    </div>
  </section>

  <section class="career card">
    <h2>Career Journey</h2>
    <ol class="timeline">
      <li><span class="year">[Year]</span> [Early career milestone]</li>
      <li><span class="year">[Year]</span> [Major breakthrough]</li>
      <li><span class="year">[Year]</span> [Recent achievement]</li>
      <li><span class="year">[Year]</span> [Current projects/status]</li>
    </ol>
  </section>

  <section class="facts card">
    <h2>Lesser Known Facts</h2>
    <ul class="bullets">
      <li>[Interesting fact about their early life]</li>
      <li>[Lesser known achievement or talent]</li>
      <li>[Unique habit or characteristic]</li>
      <li>[Philanthropic work or social causes]</li>
      <li>[Fun fact or trivia]</li>
    </ul>
  </section>

  <section class="conclusion card">
    <h2>Conclusion</h2>
    <p>Write a concluding paragraph summarizing {name}'s impact, legacy, and current status. Keep it positive and informative.</p>
  </section>
</article>

IMPORTANT: Replace ALL bracketed placeholders with actual information about {name}. Return ONLY the complete HTML article."""


def build_continue_prompt(name: str, already: str) -> str:
    return f"""Continue completing the biography HTML for {name}. The current content ends with:

{already[-1000:]}

Complete the remaining sections with proper closing tags. Fill all remaining placeholders with actual information about {name}. Return only the HTML continuation needed."""


# === API HELPERS ===
def call_gemini_with_retry(prompt: str) -> str:
    """Call Gemini API with proper URL format and retry logic"""
    url = f"{GEMINI_BASE_URL}?key={API_KEY}"

    headers = {"Content-Type": "application/json"}

    body = {
        "contents": [{
            "parts": [{
                "text": prompt
            }]
        }],
        "generationConfig": {
            "temperature": TEMPERATURE,
            "topK": 40,
            "topP": 0.95,
            "maxOutputTokens": MAX_TOKENS,
            "candidateCount": 1
        },
        "safetySettings": [{
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }, {
            "category": "HARM_CATEGORY_HATE_SPEECH",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }, {
            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }, {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_MEDIUM_AND_ABOVE"
        }]
    }

    attempt = 0
    delay = BASE_DELAY

    while attempt < MAX_RETRIES:
        try:
            print(f"API call attempt {attempt + 1}/{MAX_RETRIES}")

            response = requests.post(url,
                                     headers=headers,
                                     json=body,
                                     timeout=TIMEOUT)

            if response.status_code == 200:
                data = response.json()

                if 'candidates' in data and len(data['candidates']) > 0:
                    candidate = data['candidates'][0]
                    if 'content' in candidate:
                        parts = candidate['content'].get('parts', [])
                        if parts and 'text' in parts[0]:
                            return parts[0]['text']
                        else:
                            raise ValueError("No text content in API response")
                    else:
                        finish_reason = candidate.get('finishReason',
                                                      'UNKNOWN')
                        raise ValueError(
                            f"Content blocked or unavailable. Reason: {finish_reason}"
                        )
                else:
                    raise ValueError("No candidates in API response")

            elif response.status_code == 429:
                print(f"Rate limited. Waiting {delay} seconds before retry...")
                time.sleep(delay)
                delay = min(delay * BACKOFF_MULTIPLIER, MAX_DELAY)
                attempt += 1

            elif response.status_code == 400:
                error_text = response.text
                print(f"Bad request error: {error_text}")
                raise requests.HTTPError(f"400 Bad Request: {error_text}")

            elif response.status_code == 403:
                error_text = response.text
                print(f"API key error: {error_text}")
                raise requests.HTTPError(
                    f"403 Forbidden - Check your API key: {error_text}")

            else:
                response.raise_for_status()

        except requests.Timeout:
            print(f"Request timeout. Retrying in {delay} seconds...")
            time.sleep(delay)
            delay = min(delay * BACKOFF_MULTIPLIER, MAX_DELAY)
            attempt += 1

        except requests.ConnectionError as e:
            print(f"Connection error: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)
            delay = min(delay * BACKOFF_MULTIPLIER, MAX_DELAY)
            attempt += 1

        except ValueError as e:
            raise e

        except Exception as e:
            print(f"Unexpected error: {e}")
            raise e

    raise requests.HTTPError(
        f"Failed to get response after {MAX_RETRIES} attempts")


def looks_incomplete(html: str) -> bool:
    """Check if HTML biography looks incomplete"""
    if not html or "</article>" not in html:
        return True

    placeholders = ["[", "Write an engaging", "Provide details about"]
    return any(placeholder in html for placeholder in placeholders)


def sanitize_article(fragment: str) -> str:
    """Extract and clean the article HTML"""
    fragment = re.sub(r'```html\s*', '', fragment)
    fragment = re.sub(r'```\s*$', '', fragment)

    match = re.search(
        r'(<article[^>]*class="[^"]*bio[^"]*"[^>]*>.*?</article>)', fragment,
        re.DOTALL | re.IGNORECASE)
    return match.group(1) if match else fragment


# === MAIN ROUTE ===
@app.route("/bio", methods=["GET"])
def bio():
    if not API_KEY:
        return jsonify({
            "status":
            "error",
            "message":
            "GEMINI_API_KEY not configured. Please set your API key in environment variables."
        }), 500

    name = (request.args.get("name") or "").strip()
    image_url = (request.args.get("image") or "").strip() or None
    force_refresh = request.args.get("refresh", "false").lower() == "true"

    if not name:
        return jsonify({
            "status":
            "error",
            "message":
            "Please provide a name using ?name=PersonName"
        }), 400

    cache = load_cache()
    cache_key = get_cache_key(name, image_url)

    if not force_refresh and cache_key in cache:
        print(f"✅ Returning cached biography for: {name}")
        return jsonify({
            "status": "success",
            "name": name,
            "model": MODEL,
            "html": cache[cache_key],
            "cached": True
        })

    try:
        print(f"🔄 Generating new biography for: {name}")

        html = call_gemini_with_retry(build_first_prompt(name, image_url))
        html = sanitize_article(html)

        tries = 0
        while looks_incomplete(html) and tries < CONTINUE_TRIES:
            print(
                f"🔄 Biography incomplete, continuing... (attempt {tries + 1}/{CONTINUE_TRIES})"
            )
            try:
                addition = call_gemini_with_retry(
                    build_continue_prompt(name, html))
                html = html + "\n" + sanitize_article(addition)
                tries += 1
            except Exception as e:
                print(f"⚠️ Continue attempt failed: {e}")
                break

        html = html.replace("```html", "").replace("```", "")

        cache[cache_key] = html
        save_cache(cache)
        print(f"✅ Biography cached successfully for: {name}")

        return jsonify({
            "status": "success",
            "name": name,
            "model": MODEL,
            "html": html,
            "cached": False
        })

    except requests.HTTPError as http_err:
        error_message = str(http_err)
        status_code = 500

        if "429" in error_message:
            error_message = "Rate limit exceeded. Please wait a few minutes and try again."
            status_code = 429
        elif "403" in error_message:
            error_message = "API authentication failed. Please check your GEMINI_API_KEY."
            status_code = 403
        elif "400" in error_message:
            error_message = "Invalid request format. Please check your input."
            status_code = 400

        return jsonify({
            "status":
            "error",
            "type":
            "api_error",
            "model":
            MODEL,
            "message":
            error_message,
            "suggestion":
            "Try again later or check your API configuration"
        }), status_code

    except ValueError as val_err:
        return jsonify({
            "status":
            "error",
            "type":
            "content_error",
            "model":
            MODEL,
            "message":
            str(val_err),
            "suggestion":
            "The content may have been blocked. Try a different name."
        }), 422

    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return jsonify({
            "status": "error",
            "type": "runtime_error",
            "model": MODEL,
            "message": str(e)
        }), 500


# === PREVIEW ROUTE ===
@app.route("/preview", methods=["GET"])
def preview():
    """HTML preview of biography"""
    name = (request.args.get("name") or "").strip()
    image_url = (request.args.get("image") or "").strip()

    if not name:
        return make_response(
            "<h1>Preview Mode</h1><p>Add ?name=PersonName to see a biography preview</p>",
            400)

    # Call the bio function directly and get its response
    with app.test_request_context(f'/bio?name={name}&image={image_url}'):
        bio_response = bio()

    if bio_response.status_code != 200:
        data = bio_response.get_json()
        error_html = f"""
        <h1>Error</h1>
        <p><strong>Status:</strong> {bio_response.status_code}</p>
        <p><strong>Message:</strong> {data.get('message', 'Unknown error')}</p>
        """
        return make_response(error_html, bio_response.status_code)

    data = bio_response.get_json()
    article = data["html"]

    html = f"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>{name} - Biography Preview</title>
    <style>
        body {{ 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6; 
            margin: 0; 
            padding: 20px;
            background: #f5f5f5;
        }}
        .bio {{ 
            max-width: 1200px; 
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            overflow: hidden;
        }}
        .hero {{ 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 2rem;
            text-align: center;
        }}
        .title {{ margin: 0.5rem 0; font-size: 2rem; }}
        .meta {{ opacity: 0.9; margin: 0; }}
        .summary {{ padding: 2rem; background: #f8f9fa; }}
        .grid {{ 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); 
            gap: 1.5rem;
            padding: 2rem;
        }}
        .card {{ 
            border: 1px solid #e9ecef; 
            border-radius: 8px; 
            padding: 1.5rem;
            background: white;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }}
        .card h2 {{ 
            margin-top: 0; 
            color: #495057;
            border-bottom: 2px solid #667eea;
            padding-bottom: 0.5rem;
        }}
        .kv {{ list-style: none; padding: 0; margin: 0; }}
        .kv li {{ 
            margin-bottom: 0.75rem; 
            padding: 0.5rem 0;
            border-bottom: 1px solid #f1f3f4;
        }}
        .kv li:last-child {{ border-bottom: none; }}
        .portrait {{ 
            max-width: 150px; 
            border-radius: 50%; 
            margin-bottom: 1rem;
            border: 4px solid rgba(255,255,255,0.3);
        }}
        .timeline {{ padding-left: 0; }}
        .timeline li {{ margin-bottom: 1rem; position: relative; }}
        .year {{ 
            background: #667eea; 
            color: white; 
            padding: 0.25rem 0.5rem; 
            border-radius: 4px; 
            font-weight: bold;
            margin-right: 0.5rem;
        }}
        .bullets {{ padding-left: 1.5rem; }}
        .bullets li {{ margin-bottom: 0.5rem; }}
        .links {{ list-style: none; padding: 0; }}
        .links li {{ 
            margin-bottom: 0.5rem;
            padding: 0.5rem;
            background: #f8f9fa;
            border-radius: 4px;
        }}
        @media (max-width: 768px) {{
            .grid {{ grid-template-columns: 1fr; padding: 1rem; }}
            body {{ padding: 10px; }}
        }}
    </style>
</head>
<body>
{article}
</body>
</html>"""
    return make_response(html)


# === UTILITY ROUTES ===
@app.route("/cache/clear", methods=["POST"])
def clear_cache():
    """Clear the biography cache"""
    try:
        if os.path.exists(CACHE_FILE):
            os.remove(CACHE_FILE)
        return jsonify({
            "status": "success",
            "message": "Cache cleared successfully"
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/cache/stats", methods=["GET"])
def cache_stats():
    """Get cache statistics"""
    cache = load_cache()
    return jsonify({
        "total_entries": len(cache),
        "cache_file": CACHE_FILE,
        "cache_exists": os.path.exists(CACHE_FILE)
    })


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "api_key_configured": bool(API_KEY),
        "model": MODEL,
        "version": "2.0"
    })


@app.route("/", methods=["GET"])
def index():
    """API documentation"""
    return jsonify({
        "service": "Paradum Biography API",
        "version": "2.0",
        "endpoints": {
            "/bio":
            "Generate biography (GET: ?name=PersonName&image=URL&refresh=true)",
            "/preview": "HTML preview (GET: ?name=PersonName)",
            "/health": "Health check",
            "/cache/stats": "Cache statistics",
            "/cache/clear": "Clear cache (POST)"
        },
        "example": "/bio?name=Shah Rukh Khan"
    })


if __name__ == "__main__":
    print("🚀 Paradum Biography API v2.0 Starting...")
    print(f"📊 Model: {MODEL}")
    print(f"💾 Cache: {CACHE_FILE}")
    print(f"🔧 API Key: {'✅ Configured' if API_KEY else '❌ Missing'}")
    print(f"🌐 Server: http://localhost:3000")

    if not API_KEY:
        print("⚠️  WARNING: Set GEMINI_API_KEY environment variable!")

    app.run(host="0.0.0.0", port=3000, debug=True)
